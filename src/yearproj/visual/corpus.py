"""Join visual inputs to canonical v2 pages and verify their PDF provenance."""

import csv
from collections import defaultdict
from pathlib import Path
from typing import Literal, TypedDict

import pymupdf

from yearproj.corpus.corpus_expansion import read_json, sha
from yearproj.corpus.document_ids import canonical_doc_id
from yearproj.corpus_rag import checksums, load_corpus, source_fields, verify_checksum

SCHEMA_VERSION = "1.0.0"

SourceStatus = Literal["ready", "missing", "corrupt", "mismatch", "unreadable"]


class PDFSource(TypedDict):
    source_status: SourceStatus
    source_reason: str | None
    source_filename: str | None
    path: str | None
    actual_pdf_sha256: str | None
    actual_pdf_page_count: int | None


class VisualPage(TypedDict):
    doc_id: str
    page_id: str
    page_num: int
    pdf_filename: str
    pdf_sha256: str
    pdf_url: str
    status: Literal["ready", "excluded"]
    reason: str | None
    text_indexable: bool
    text_source: str
    visual_review: str


class VisualDocument(PDFSource):
    doc_id: str
    pdf_filename: str
    pdf_sha256: str
    pdf_url: str
    pdf_page_count: int
    pdf_type: str
    status: SourceStatus | Literal["excluded"]
    reason: str | None
    exclusion_evidence_pages: list[int]
    pages: list[VisualPage]


class DocumentReview(TypedDict):
    decision: str
    reason: str
    evidence_pages: list[int]


def _reviews(path: Path, documents: dict[str, dict]) -> dict[str, DocumentReview]:
    result: dict[str, DocumentReview] = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if not {
            "doc_id",
            "file_sha256",
            "decision",
            "reason",
            "evidence_pages",
        }.issubset(rows.fieldnames or ()):
            raise ValueError(f"Missing columns in document review: {path}")
        for row in rows:
            doc_id = canonical_doc_id(row["doc_id"])
            document = documents.get(doc_id)
            if document is None or document["sha256"] != row["file_sha256"]:
                raise ValueError(f"Review refers to a different PDF version: {doc_id}")
            if doc_id in result:
                raise ValueError(f"Duplicate document review: {doc_id}")
            decision = row["decision"].strip()
            reason = row["reason"].strip()
            if decision not in {"exclude", "keep"} or (
                decision == "exclude" and not reason
            ):
                raise ValueError(f"Invalid document review decision: {doc_id}")
            evidence_pages = [
                int(value)
                for value in row["evidence_pages"].split(";")
                if value.strip()
            ]
            if any(not 1 <= page <= document["pages_count"] for page in evidence_pages):
                raise ValueError(f"Review evidence page out of bounds: {doc_id}")
            result[doc_id] = {
                "decision": decision,
                "reason": reason,
                "evidence_pages": evidence_pages,
            }
    return result


def _retrieval_metadata(
    json_root: Path,
    documents: dict[str, dict],
    excluded: dict[str, DocumentReview],
) -> dict[str, dict]:
    directory = json_root / "v2_1"
    filename = "retrieval_metadata.json"
    path = directory / filename
    verify_checksum(path, checksums(directory)[filename])
    rows = read_json(path)
    metadata = {row["doc_id"]: row for row in rows}
    if len(metadata) != len(rows) or metadata.keys() != documents.keys():
        raise ValueError("Retrieval metadata has duplicate or missing document IDs")
    for doc_id, row in metadata.items():
        if row["physical_page_count"] != documents[doc_id]["pages_count"]:
            raise ValueError(f"Retrieval metadata page count differs: {doc_id}")
        if row["usable_as_filter"] is not (doc_id not in excluded):
            raise ValueError(
                f"Retrieval metadata disagrees with document review: {doc_id}"
            )
    return metadata


def _local_name(filename: str) -> str:
    if (
        not filename
        or filename in {".", ".."}
        or any(char in filename for char in "/\\:")
    ):
        raise ValueError(f"Unsafe PDF filename in corpus manifest: {filename!r}")
    return filename


def _probe_pdf(path: Path, result: PDFSource, page_count: int) -> None:
    try:
        with pymupdf.open(path) as pdf:
            if not pdf.is_pdf:
                result.update(
                    source_status="corrupt",
                    source_reason="Source format is not PDF",
                )
                return
            if pdf.needs_pass:
                result.update(
                    source_status="unreadable",
                    source_reason="PDF requires a password",
                )
                return
            if pdf.is_repaired:
                result.update(
                    source_status="corrupt",
                    source_reason="PDF required repair on open",
                )
                return
            result["actual_pdf_page_count"] = pdf.page_count
    except (OSError, RuntimeError) as exc:
        result.update(
            source_status="corrupt",
            source_reason=f"PDF cannot be opened ({type(exc).__name__})",
        )
        return
    if result["actual_pdf_page_count"] != page_count:
        result.update(
            source_status="mismatch",
            source_reason="PDF page count differs from v2 manifest",
        )


def _find_pdf(root: Path, document: dict) -> PDFSource:
    names = [document["filename"]]
    if document.get("previous_filename") and document["previous_filename"] not in names:
        names.append(document["previous_filename"])
    paths = [root / _local_name(name) for name in names]
    result: PDFSource = {
        "source_status": "missing",
        "source_reason": f"No local PDF under the manifest names: {', '.join(names)}",
        "source_filename": None,
        "path": None,
        "actual_pdf_sha256": None,
        "actual_pdf_page_count": None,
    }
    for path in paths:
        try:
            digest = sha(path)
        except FileNotFoundError:
            continue
        except OSError as exc:
            if result["source_status"] == "missing":
                result.update(
                    source_status="unreadable",
                    source_reason=f"PDF bytes cannot be read ({type(exc).__name__})",
                    source_filename=path.name,
                    path=str(path),
                )
            continue
        if digest == document["sha256"]:
            result.update(
                source_status="ready",
                source_reason=None,
                source_filename=path.name,
                path=str(path),
                actual_pdf_sha256=digest,
            )
            _probe_pdf(path, result, document["pages_count"])
            return result
        if result["actual_pdf_sha256"] is None:
            result.update(
                source_status="mismatch",
                source_reason="PDF SHA-256 differs from v2 manifest",
                source_filename=path.name,
                path=str(path),
                actual_pdf_sha256=digest,
            )
    return result


def inventory(pdf_root: Path, data_root: Path) -> list[VisualDocument]:
    """Audit the PDF sources and return every canonical physical page in MAN order.

    `data_root` contains `jsons` and `meta`. Document status combines source
    availability and explicit review decisions. The initial page status expresses
    eligibility only. The caller must honor the document status before rendering.
    """
    json_root = data_root / "jsons"
    pages, documents, diagnostics = load_corpus(json_root)
    reviews = _reviews(data_root / "meta" / "document_review.csv", documents)
    excluded = {
        key: value for key, value in reviews.items() if value["decision"] == "exclude"
    }
    metadata = _retrieval_metadata(json_root, documents, excluded)
    grouped: dict[str, list[VisualPage]] = defaultdict(list)

    for page in pages:
        doc_id = page["doc_id"]
        info = source_fields(page, documents[doc_id])
        diagnostics_row = diagnostics[page["page_id"]]
        review = excluded.get(doc_id)
        indexable = diagnostics_row["indexable_after"]
        if indexable is not True and indexable is not False:
            raise ValueError(f"Invalid text indexability: {page['page_id']}")
        grouped[doc_id].append(
            VisualPage(
                **info,
                status="excluded" if review else "ready",
                reason=review["reason"] if review else None,
                text_indexable=indexable and metadata[doc_id]["usable_as_filter"],
                text_source=diagnostics_row["text_source"],
                visual_review=diagnostics_row["visual_review"],
            )
        )

    result = []
    root = pdf_root.absolute()
    for doc_id in sorted(documents, key=lambda value: int(value.removeprefix("MAN-"))):
        document = documents[doc_id]
        source = _find_pdf(root, document)
        review = excluded.get(doc_id)
        result.append(
            VisualDocument(
                **source,
                doc_id=doc_id,
                pdf_filename=document["filename"],
                pdf_sha256=document["sha256"],
                pdf_url=document["drive_url"],
                pdf_page_count=document["pages_count"],
                pdf_type=document.get("pdf_type", ""),
                status="excluded" if review else source["source_status"],
                reason=review["reason"] if review else source["source_reason"],
                exclusion_evidence_pages=review["evidence_pages"] if review else [],
                pages=sorted(grouped[doc_id], key=lambda page: page["page_num"]),
            )
        )
    return result
