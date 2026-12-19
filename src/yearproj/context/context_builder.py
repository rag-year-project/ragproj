"""Prepare source-grounded context from ranked page or chunk hits."""

import json
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from math import log
from pathlib import Path
from typing import Literal, Protocol, cast

from yearproj.corpus.corpus_loader import Page, PageKey
from yearproj.corpus_rag import DATA, load_corpus
from yearproj.retrieval.lexical_retrieval import tokenize
from yearproj.retrieval.retrieval_context import model_key
from yearproj.retrieval.retrieval_contract import (
    EvidenceSource,
    RankedHit,
    evidence_records,
)
from yearproj.retrieval.retrieval_v3_data import read_jsonl
from yearproj.retrieval.staged_retrieval import Query, content_query

CitationFormat = Literal["expanded", "compact", "fragments"]
ContextStrategy = Literal["C1", "C2", "C3", "C4"]

_VISUAL_REQUEST = re.compile(
    r"\b(?:рисунк\w*|рисунок|изображени\w*|пиктограмм\w*|символ\w*|"
    r"схем\w*|диаграмм\w*|шкал\w*|квадрат\w*|тест[\s-]*полоск\w*|"
    r"figure|diagram|pictogram|icon|test strip)\b",
    re.IGNORECASE,
)


class Tokenizer(Protocol):
    def encode(self, text: str, /) -> Sequence[int]: ...


class EvidenceBudgetError(ValueError):
    """The budget cannot hold the complete, fixed diagnostic evidence."""


@dataclass(frozen=True)
class _CorpusSource:
    source: Mapping[PageKey, Page]

    def evidence_text(self, doc_id: str, page_num: int) -> str:
        return self.source[doc_id, page_num].text


def _estimate_tokens(text: str) -> int:
    """Fallback in UTF-8 bytes, a conservative proxy for byte-level BPE."""
    return len(text.encode("utf-8"))


@dataclass(frozen=True)
class ContextSource:
    hit: RankedHit
    page_id: str | None
    retrieval_rank: int
    pdf_url: str | None
    pdf_filename: str | None
    pdf_sha256: str | None
    model: str | None
    brand: str | None
    category: str | None
    applicability: str
    text_source: str | None
    corpus_revision: str
    method: str
    table_num: int | None
    table_row: int | None
    source_text: str
    context_start: int = 0

    @property
    def context_span(self) -> tuple[int, int]:
        """Half-open character range within the displayed evidence block."""
        return self.context_start, self.context_start + len(self.source_text)

    def citation(self) -> dict:
        return {
            "doc_id": self.hit.doc_id,
            "page_num": self.hit.page_num,
            "page_id": self.page_id,
            "chunk_id": self.hit.chunk_id,
            "start_char": self.hit.start,
            "end_char": self.hit.end,
            "kind": self.hit.kind,
            "pdf_url": self.pdf_url,
            "model": self.model,
            "applicability": self.applicability,
            "table_num": self.table_num,
            "table_row": self.table_row,
        }


@dataclass(frozen=True)
class ContextEvidence:
    source_text: str
    sources: tuple[ContextSource, ...]


@dataclass(frozen=True)
class EvidenceFragment:
    source: ContextSource
    start: int
    end: int

    @property
    def text(self) -> str:
        return self.source.source_text[self.start : self.end]

    @property
    def page_span(self) -> tuple[int, int] | None:
        """Half-open offsets in the canonical page text, absent for table transcriptions."""
        origin = self.source.hit.start
        return None if origin is None else (origin + self.start, origin + self.end)


@dataclass(frozen=True)
class ContextResult:
    question: Query
    evidence: tuple[ContextEvidence, ...]
    text: str
    token_count: int
    token_budget: int
    token_count_is_estimate: bool
    limits: tuple[str, ...]
    clarification: str | None
    reference_scope: str = ""
    citation_format: CitationFormat = "expanded"

    def citations(self) -> dict[str, ContextSource]:
        """Resolve the final context's IDs to their own attributable source excerpts."""
        return {
            _citation_id(self.reference_scope, block, n): source
            for block, item in enumerate(self.evidence, 1)
            for n, source in enumerate(item.sources, 1)
        }

    def fragment_citations(self) -> dict[str, EvidenceFragment]:
        """Resolve only fragments from the final, token-budgeted evidence."""
        if self.citation_format != "fragments":
            return {}
        return _fragments(self.evidence, self.reference_scope)


def _source(record: dict, hit: RankedHit, rank: int) -> ContextSource:
    return ContextSource(
        hit=hit,
        page_id=record["page_id"],
        retrieval_rank=rank,
        pdf_url=record["pdf_url"],
        pdf_filename=record["pdf_filename"],
        pdf_sha256=record["pdf_sha256"],
        model=record["model"],
        brand=record["brand"],
        category=record["category"],
        applicability=record["applicability"],
        text_source=record["text_source"],
        corpus_revision=record["corpus_revision"],
        method=record["method"],
        table_num=record["table_num"],
        table_row=record["table_row"],
        source_text=record["source_text"],
    )


def _deduplicate(items: Sequence[ContextEvidence]) -> tuple[ContextEvidence, ...]:
    """Union overlapping original ranges, then share identical text with all citations."""
    pages: defaultdict[PageKey, list[ContextEvidence]] = defaultdict(list)
    ordered: list[ContextEvidence] = []
    position = {item.sources[0].hit: i for i, item in enumerate(items)}
    for item in items:
        hit = item.sources[0].hit
        if hit.start is None:
            ordered.append(item)
        else:
            pages[hit.key].append(item)
    for fragments in pages.values():
        # Only chunk hits with validated integer ranges enter these groups.
        fragments.sort(key=lambda item: cast(int, item.sources[0].hit.start))
        merged = fragments[0]
        start = cast(int, merged.sources[0].hit.start)
        end = cast(int, merged.sources[0].hit.end)
        for item in fragments[1:]:
            hit = item.sources[0].hit
            hit_start, hit_end = cast(int, hit.start), cast(int, hit.end)
            if hit_start > end:
                ordered.append(merged)
                merged, start, end = item, hit_start, hit_end
                continue
            merged = ContextEvidence(
                merged.source_text + item.source_text[end - hit_start :],
                (
                    *merged.sources,
                    replace(item.sources[0], context_start=hit_start - start),
                ),
            )
            end = max(end, hit_end)
        ordered.append(merged)
    ordered.sort(key=lambda item: min(position[source.hit] for source in item.sources))
    identical: defaultdict[tuple[str, str], list[ContextSource]] = defaultdict(list)
    for item in ordered:
        identical[item.sources[0].hit.kind, item.source_text].extend(item.sources)
    return tuple(
        ContextEvidence(
            body, tuple(sorted(sources, key=lambda source: position[source.hit]))
        )
        for (_, body), sources in identical.items()
    )


def _render(evidence: Sequence[ContextEvidence]) -> str:
    return "\n".join(
        json.dumps(
            {
                "source_text": item.source_text,
                "sources": [s.citation() for s in item.sources],
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
        for item in evidence
    )


def _citation_id(scope: str, block: int, source: int) -> str:
    label = f"E{block}.{source}"
    return f"{scope}:{label}" if scope else label


_FRAGMENT_BREAK = re.compile(r"(?<=[.!?;])\s+|\n\s*\n")
_MAX_FRAGMENT_LENGTH = 160


def _fragment_spans(text: str) -> Iterable[tuple[int, int]]:
    """Split at preferred punctuation or whitespace while retaining original slices."""
    cursor = 0
    while cursor < len(text):
        stop = min(cursor + _MAX_FRAGMENT_LENGTH, len(text))
        if stop < len(text) and not text[stop].isspace():
            window = text[cursor:stop]
            preferred = [
                match.start()
                for match in _FRAGMENT_BREAK.finditer(window)
                if match.start() >= _MAX_FRAGMENT_LENGTH // 2
            ]
            spaces = [match.start() for match in re.finditer(r"\s", window)]
            stop = cursor + (preferred or spaces or [_MAX_FRAGMENT_LENGTH])[-1]
            if stop == cursor:
                stop = cursor + _MAX_FRAGMENT_LENGTH
        start = cursor + len(text[cursor:stop]) - len(text[cursor:stop].lstrip())
        end = cursor + len(text[cursor:stop].rstrip())
        if end > start:
            yield start, end
        cursor = stop


def _fragments(
    evidence: Sequence[ContextEvidence], scope: str
) -> dict[str, EvidenceFragment]:
    result: dict[str, EvidenceFragment] = {}
    for item in evidence:
        for source in item.sources:
            for start, end in _fragment_spans(source.source_text):
                label = f"F{len(result) + 1}"
                result[f"{scope}:{label}" if scope else label] = EvidenceFragment(
                    source, start, end
                )
    return result


def render_context(
    evidence: Sequence[ContextEvidence],
    *,
    citation_format: CitationFormat = "expanded",
    reference_scope: str = "",
) -> str:
    """Serialize evidence with per-source attribution when references are presented."""
    if citation_format == "fragments":
        rows = defaultdict(list)
        for identifier, fragment in _fragments(evidence, reference_scope).items():
            rows[fragment.source].append([identifier, fragment.text])
        return "\n".join(
            json.dumps(
                {
                    "model": source.model,
                    "applicability": source.applicability,
                    "source_id": source.hit.doc_id,
                    "fragments": fragments,
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )
            for source, fragments in rows.items()
        )
    if citation_format == "expanded" and not reference_scope:
        return _render(evidence)

    lines = []
    for block, item in enumerate(evidence, 1):
        sources: list[list[str | int | None] | dict[str, object]] = []
        spans: dict[str, tuple[int, int]] = {}
        for n, source in enumerate(item.sources, 1):
            label = _citation_id(reference_scope, block, n)
            span = source.context_span
            if span != (0, len(item.source_text)):
                spans[label] = span
            if citation_format == "compact":
                sources.append(
                    [
                        label,
                        source.hit.doc_id,
                        source.hit.page_num,
                        source.model,
                        source.applicability,
                        source.hit.kind,
                    ]
                )
            else:
                sources.append(
                    {
                        "citation_id": label,
                        **source.citation(),
                    }
                )
        row: dict[str, object] = {"source_text": item.source_text, "sources": sources}
        if spans:
            row["source_spans"] = spans
        lines.append(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
    return "\n".join(lines)


def _strategy_order(
    order: list[int],
    candidates: Sequence[tuple[int, RankedHit]],
    strategy: ContextStrategy,
) -> list[int]:
    """Reorder the scored candidates using the selected context selection policy."""
    if strategy == "C1":
        return order
    if strategy == "C2":
        return sorted(order, key=lambda i: candidates[i][0])

    pages: defaultdict[PageKey, list[int]] = defaultdict(list)
    for index in order:
        pages[candidates[index][1].key].append(index)
    if strategy == "C3":
        return [
            group[round_index]
            for round_index in range(max(map(len, pages.values()), default=0))
            for group in pages.values()
            if round_index < len(group)
        ]

    neighbors = {}
    for group in pages.values():
        anchor = candidates[group[0]][1]
        if anchor.start is None:
            continue
        # The filter guarantees that starts are integers; RankedHit validates ends.
        chunks = sorted(
            (i for i in group if candidates[i][1].start is not None),
            key=lambda i: cast(int, candidates[i][1].start),
        )
        before = [i for i in chunks if cast(int, candidates[i][1].start) < anchor.start]
        after = [i for i in chunks if cast(int, candidates[i][1].start) > anchor.start]
        surrounding = []
        if before and cast(int, candidates[before[-1]][1].end) >= anchor.start:
            surrounding.append(before[-1])
        if after and cast(int, candidates[after[0]][1].start) <= cast(int, anchor.end):
            surrounding.append(after[0])
        neighbors[group[0]] = surrounding
    return list(
        dict.fromkeys(
            i for anchor in order for i in (anchor, *neighbors.get(anchor, ()))
        )
    )


def _rank_context(
    question: Query,
    records: Sequence[dict],
    candidates: Sequence[tuple[int, RankedHit]],
) -> list[int]:
    query_terms = set(
        tokenize(content_query(question.text, question.brand, question.category))
    )
    # Ignore short function words while retaining numbers and technical codes.
    query_terms = {word for word in query_terms if len(word) >= 3 or word.isnumeric()}
    matches = [
        query_terms.intersection(tokenize(record["source_text"])) for record in records
    ]
    weights = {
        word: log((len(records) + 1) / (sum(word in terms for terms in matches) + 1))
        + 1
        for word in query_terms
    }
    relevance = [sum(weights[word] for word in sorted(terms)) for terms in matches]
    # Use the incoming rank rather than numerical scores from incompatible retrievers.
    return sorted(
        range(len(records)),
        key=lambda i: (
            -(relevance[i] / (1 + log(candidates[i][0]))),
            candidates[i][0],
            i,
        ),
    )


class ContextBuilder:
    """Select evidence from corpus_rag exports on retrieved physical pages."""

    def __init__(
        self,
        source: EvidenceSource,
        manifest: Mapping[str, dict],
        chunks: Iterable[dict],
        *,
        corpus_revision: str,
        require_all: bool = False,
    ):
        self.source = source
        self.manifest = manifest
        self.corpus_revision = corpus_revision
        self._require_all = require_all
        self.chunks: dict[str | None, dict] = {}
        self.by_page: dict[PageKey, list[RankedHit]] = defaultdict(list)
        for row in chunks:
            hit = RankedHit.from_corpus_chunk(row, 0)
            if hit.chunk_id in self.chunks:
                raise ValueError(f"Duplicate corpus chunk: {hit.chunk_id}")
            self.chunks[hit.chunk_id] = row
            self.by_page[hit.key].append(hit)

    @classmethod
    def from_export(cls, chunks_path: Path, *, data: Path = DATA) -> "ContextBuilder":
        """Open a corpus_rag export against the checked canonical v2 release."""
        pages, manifest, _ = load_corpus(data)
        source = _CorpusSource(
            {
                (row["doc_id"], row["page_num"]): Page(
                    row["doc_id"], row["page_num"], row["text"], row["page_id"]
                )
                for row in pages
            }
        )
        return cls(source, manifest, read_jsonl(chunks_path), corpus_revision="v2")

    def _candidates(self, hits: Sequence[RankedHit]) -> list[tuple[int, RankedHit]]:
        seen = set()
        candidates = []
        for rank, hit in enumerate(hits, 1):
            if (
                hit.page_id is not None
                and hit.page_id != self.source.source[hit.key].page_id
            ):
                raise ValueError(f"Invalid page_id for {hit.key}")
            if hit.chunk_id is not None:
                if hit.chunk_id not in self.chunks:
                    raise ValueError(f"Chunk absent from corpus export: {hit.chunk_id}")
                exported = RankedHit.from_corpus_chunk(
                    self.chunks[hit.chunk_id], hit.score
                )
                if hit != exported and hit != replace(exported, page_id=None):
                    raise ValueError(f"Hit differs from corpus export: {hit.chunk_id}")
                expanded = [exported]
            else:
                expanded = [
                    replace(item, score=hit.score)
                    for item in self.by_page.get(hit.key, ())
                ]
            for item in expanded:
                if item.chunk_id not in seen:
                    seen.add(item.chunk_id)
                    candidates.append((rank, item))
        return candidates

    def build(
        self,
        question: Query | str,
        hits: Sequence[RankedHit],
        *,
        token_budget: int = 8192,
        tokenizer: Tokenizer | Callable[[str], int] | None = None,
        method: str = "unspecified",
        clarification: str | None = None,
        citation_format: CitationFormat = "expanded",
        strategy: ContextStrategy = "C1",
        reference_scope: str = "",
    ) -> ContextResult:
        """Count the exact rendered evidence with encode or a token-count callable."""
        if type(token_budget) is not int or token_budget < 0:
            raise ValueError("token_budget must be a nonnegative integer")
        if citation_format not in ("expanded", "compact", "fragments"):
            raise ValueError("Unknown citation format")
        if strategy not in ("C1", "C2", "C3", "C4"):
            raise ValueError("Unknown context strategy")
        if not isinstance(reference_scope, str) or (
            reference_scope and not re.fullmatch(r"[A-Za-z0-9_-]+", reference_scope)
        ):
            raise ValueError("reference_scope must be an alphanumeric identifier")
        if isinstance(question, str):
            question = Query(question)

        def count(text: str) -> int:
            if tokenizer is None:
                return _estimate_tokens(text)
            if hasattr(tokenizer, "encode"):
                return len(tokenizer.encode(text))
            return tokenizer(text)

        candidates = self._candidates(hits) if question.text.strip() else []
        if self._require_all and len(candidates) != len(self.chunks):
            raise ValueError("Incomplete fixed diagnostic evidence")
        records = evidence_records(
            self.source,
            [hit for _, hit in candidates],
            self.manifest,
            method=method,
            corpus_revision=self.corpus_revision,
            chunks=self.chunks,
        )

        def item(index: int) -> ContextEvidence:
            rank, hit = candidates[index]
            record = records[index]
            return ContextEvidence(record["source_text"], (_source(record, hit, rank),))

        def render(
            items: Sequence[ContextEvidence],
        ) -> tuple[tuple[ContextEvidence, ...], str, int]:
            evidence = _deduplicate(items)
            text = render_context(
                evidence,
                citation_format=citation_format,
                reference_scope=reference_scope,
            )
            cost = count(text)
            if type(cost) is not int or cost < 0:
                raise ValueError(
                    "Tokenizer must return a nonnegative integer token count"
                )
            return evidence, text, cost

        skipped = False
        if self._require_all:
            evidence, text, used = render([item(i) for i in range(len(records))])
            if used > token_budget:
                raise EvidenceBudgetError(
                    f"Fixed diagnostic evidence needs {used} tokens, budget {token_budget}"
                )
        else:
            order = _rank_context(question, records, candidates)
            selected: list[ContextEvidence] = []
            evidence, text, used = (), "", 0
            for index in _strategy_order(order, candidates, strategy):
                candidate = item(index)
                trial = render([*selected, candidate])
                if trial[2] > token_budget:
                    skipped = True
                    continue
                selected.append(candidate)
                evidence, text, used = trial

        limits = []
        if not evidence:
            limits.append("no_evidence")
        if skipped:
            limits.append("token_budget_exhausted")
        if _VISUAL_REQUEST.search(question.text):
            limits.append("visual_check_required")
        sources = [source for item in evidence for source in item.sources]
        model = model_key(question.model)
        if clarification or (
            sources
            and (
                not model
                or any(model_key(source.model or "") != model for source in sources)
            )
        ):
            limits.append("needs_model_confirmation")
        return ContextResult(
            question,
            evidence,
            text,
            used,
            token_budget,
            tokenizer is None,
            tuple(limits),
            clarification,
            reference_scope,
            citation_format,
        )
