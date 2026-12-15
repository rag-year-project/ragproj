"""Изолированный контроль генератора на проверенных интервалах оригинальных PDF."""

import json
from dataclasses import dataclass
from hashlib import file_digest, sha256
from pathlib import Path

from yearproj.context.context_builder import ContextBuilder, EvidenceBudgetError
from yearproj.retrieval.rag_retrieval import RetrievalRun
from yearproj.retrieval.retrieval_contract import RankedHit, unique_pages
from yearproj.retrieval.staged_retrieval import Query

_SPAN_FIELDS = {
    "doc_id",
    "page_num",
    "page_id",
    "start_char",
    "end_char",
    "pdf_sha256",
    "text_sha256",
    "pdf_check",
}
_SCOPES = {
    "sufficient_for_target_manual",
    "partial_documented_scope",
    "clarification_only",
}
_PDF_CHECKS = {"native_layout_checked", "visual_ocr_checked"}


@dataclass(frozen=True)
class EvidenceOracle:
    """Выдаёт только заранее сверенные фрагменты одного диагностического случая."""

    builder: ContextBuilder
    hits: tuple[RankedHit, ...]
    textual_scope: str
    limitations: tuple[str, ...]
    method = "evidence-oracle"

    def search(self, query: Query, top_k: int = 10) -> RetrievalRun:
        """Не сокращать заданный комплект доказательств ради лимита страниц."""
        if not query.text.strip() or type(top_k) is not int or top_k < 1:
            raise ValueError("Evidence Oracle requires a question and a positive top_k")
        if len(unique_pages(self.hits)) > top_k:
            raise EvidenceBudgetError(
                "top_k excludes part of the fixed diagnostic evidence"
            )
        docs = tuple(dict.fromkeys(hit.doc_id for hit in self.hits))
        return RetrievalRun(self.hits, docs, frozenset(docs), "", "")


def _check_pdf(path: Path, expected: str) -> None:
    with path.open("rb") as stream:
        actual = file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Evidence Oracle PDF checksum differs: {path.name}")


def _span(
    row: dict, builder: ContextBuilder, pdf_root: Path | None, verified: set[str]
) -> dict:
    if not isinstance(row, dict) or row.keys() != _SPAN_FIELDS:
        raise ValueError("Unexpected fields in Evidence Oracle span")
    doc_id, page_num = row["doc_id"], row["page_num"]
    start, end = row["start_char"], row["end_char"]
    if (
        not isinstance(doc_id, str)
        or type(page_num) is not int
        or page_num < 1
        or type(start) is not int
        or type(end) is not int
        or not 0 <= start < end
        or not isinstance(row["pdf_check"], str)
        or row["pdf_check"] not in _PDF_CHECKS
    ):
        raise ValueError("Invalid Evidence Oracle source coordinates")

    doc = builder.manifest.get(doc_id)
    page = builder.source.source.get((doc_id, page_num))
    if (
        doc is None
        or page is None
        or not page.page_id
        or row["page_id"] != page.page_id
    ):
        raise ValueError(
            f"Evidence Oracle physical page or page_id differs: {(doc_id, page_num)}"
        )
    pdf_sha = doc.get("sha256")
    if (
        not isinstance(pdf_sha, str)
        or len(pdf_sha) != 64
        or row["pdf_sha256"] != pdf_sha
    ):
        raise ValueError(
            f"Evidence Oracle PDF checksum differs from manifest: {doc_id}"
        )

    text = builder.source.evidence_text(doc_id, page_num)
    fragment = text[start:end]
    if end > len(text) or not fragment.strip():
        raise ValueError(
            f"Evidence Oracle range is empty or outside the page: {page.page_id}"
        )
    if row["text_sha256"] != sha256(fragment.encode("utf-8")).hexdigest():
        raise ValueError(
            f"Evidence Oracle canonical text checksum differs: {page.page_id}"
        )

    if pdf_root is not None and doc_id not in verified:
        filename = doc.get("filename")
        if (
            not isinstance(filename, str)
            or not filename
            or Path(filename).name != filename
        ):
            raise ValueError(f"Invalid original PDF filename: {doc_id}")
        _check_pdf(pdf_root / filename, pdf_sha)
        verified.add(doc_id)

    return {
        "doc_id": doc_id,
        "page_num": page_num,
        "page_id": page.page_id,
        "chunk_id": f"{page.page_id}:oracle:{start}-{end}",
        "kind": "page_text",
        "start_char": start,
        "end_char": end,
        "pdf_sha256": pdf_sha,
        "text": fragment,
        "text_source": row["pdf_check"],
    }


def load_evidence_oracles(
    path: Path, builder: ContextBuilder, *, pdf_root: Path | None = None
) -> dict[str, EvidenceOracle]:
    """Восстановить точный текст по координатам и контрольным суммам, без ответов Gold."""
    payload = json.loads(path.read_bytes())
    if (
        not isinstance(payload, dict)
        or payload.keys() != {"version", "corpus_revision", "cases"}
        or type(payload["version"]) is not int
        or payload["version"] != 1
        or payload["corpus_revision"] != builder.corpus_revision
        or not isinstance(payload["cases"], dict)
        or not payload["cases"]
    ):
        raise ValueError("Unexpected Evidence Oracle catalog format or corpus revision")

    verified: set[str] = set()
    oracles = {}
    for question_id, case in payload["cases"].items():
        if (
            not question_id.strip()
            or not isinstance(case, dict)
            or case.keys() != {"textual_scope", "limitations", "spans"}
            or not isinstance(case["textual_scope"], str)
            or case["textual_scope"] not in _SCOPES
            or not isinstance(case["limitations"], list)
            or any(
                not isinstance(limit, str) or not limit.strip()
                for limit in case["limitations"]
            )
            or (
                case["textual_scope"] != "sufficient_for_target_manual"
                and not case["limitations"]
            )
            or not isinstance(case["spans"], list)
            or not case["spans"]
        ):
            raise ValueError(f"Invalid Evidence Oracle case: {question_id}")
        spans = [_span(row, builder, pdf_root, verified) for row in case["spans"]]
        fixed = ContextBuilder(
            builder.source,
            builder.manifest,
            spans,
            corpus_revision=builder.corpus_revision,
            require_all=True,
        )
        oracles[question_id] = EvidenceOracle(
            fixed,
            tuple(RankedHit.from_corpus_chunk(span, 0) for span in spans),
            case["textual_scope"],
            tuple(case["limitations"]),
        )
    return oracles
