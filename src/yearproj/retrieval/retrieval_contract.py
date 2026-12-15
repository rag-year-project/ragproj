"""Обмен ранжированием и исходными доказательствами между компонентами RAG."""

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from math import isfinite
from typing import Protocol

from yearproj.corpus.corpus_loader import Page
from yearproj.evaluation.retrieval_metrics import PageKey, _validate_page_key

from .staged_retrieval import DocumentSelection, Query


@dataclass(frozen=True)
class RankedHit:
    """Результат поиска. Границы чанка задаются в символах исходного текста v2."""

    doc_id: str
    page_num: int
    score: float
    page_id: str | None = None
    chunk_id: str | None = None
    start: int | None = None
    end: int | None = None
    kind: str = "page_text"

    def __post_init__(self) -> None:
        _validate_page_key(self.key)
        if not isfinite(self.score):
            raise ValueError("Оценка должна быть конечной")
        if self.kind not in {"page_text", "verified_table_row"}:
            raise ValueError("Неизвестный тип фрагмента корпуса")
        if self.kind == "verified_table_row":
            if not self.chunk_id or not self.page_id or self.start is not None or self.end is not None:
                raise ValueError("У проверенной строки таблицы нужны ID, символьных границ нет")
        elif self.chunk_id is None:
            if self.start is not None or self.end is not None:
                raise ValueError("Границы разрешены только для чанка")
        elif (not self.chunk_id or type(self.start) is not int or type(self.end) is not int
              or not 0 <= self.start < self.end):
            raise ValueError("У чанка нужны ID и непустой полуоткрытый диапазон")

    @property
    def key(self) -> PageKey:
        """Вернуть стабильный ключ физической страницы."""
        return self.doc_id, self.page_num

    @classmethod
    def from_corpus_chunk(cls, chunk: Mapping, score: float) -> "RankedHit":
        """Привязать оценку поиска к записи, экспортированной corpus_rag."""
        return cls(chunk["doc_id"], chunk["page_num"], score, chunk["page_id"],
                   chunk["chunk_id"], chunk.get("start_char"), chunk.get("end_char"), chunk["kind"])


class ExternalPageRetriever(Protocol):
    """Постраничная или чанковая выдача E5, лексической или гибридной модели."""

    def search(self, query: Query, *, allowed_docs: frozenset[str], top_k: int) -> Sequence[RankedHit]:
        """Вернуть отсортированные результаты в пределах разрешённых MAN."""
        ...


def unique_pages(hits: Sequence[RankedHit]) -> tuple[PageKey, ...]:
    """Агрегировать чанки до страниц по первому рангу без пересчёта score."""
    return tuple(dict.fromkeys(hit.key for hit in hits))


def search_external(
    retriever: ExternalPageRetriever, query: Query, selection: DocumentSelection, *, top_k: int,
) -> tuple[tuple[RankedHit, ...], frozenset[str]]:
    """Проверить границы адаптера и при пустом совпадении открыть разрешённый резерв."""
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k должен быть положительным целым")
    if not query.text.strip():
        return (), selection.primary_scope
    for scope in (selection.primary_scope, *selection.fallback_scopes):
        hits = tuple(retriever.search(query, allowed_docs=scope, top_k=top_k)) if scope else ()
        if len(hits) > top_k or any(hit.doc_id not in scope for hit in hits):
            raise ValueError("Внешний ретривер нарушил ограничения выдачи")
        if hits:
            return hits, scope
    return (), selection.fallback_scopes[-1] if selection.fallback_scopes else selection.primary_scope


class EvidenceSource(Protocol):
    """Канонические страницы и их оригинальный текст."""

    @property
    def source(self) -> Mapping[PageKey, Page]: ...

    def evidence_text(self, doc_id: str, page_num: int) -> str: ...


def evidence_records(
    engine: EvidenceSource, hits: Sequence[RankedHit], manifest: Mapping[str, dict], *,
    method: str, corpus_revision: str, chunking: Mapping | None = None,
    chunks: Mapping[str, dict] | None = None,
) -> list[dict]:
    """Собрать контекст из оригинального текста. Поисковое расширение сюда не попадает."""
    result = []
    for rank, hit in enumerate(hits, 1):
        page = engine.source[hit.key]
        if hit.page_id is not None and hit.page_id != page.page_id:
            raise ValueError(f"Неверный page_id для {hit.key}")
        doc = manifest[hit.doc_id]
        text = engine.evidence_text(*hit.key)
        if hit.end is not None and hit.end > len(text):
            raise ValueError(f"Чанк выходит за исходный текст {hit.key}")
        fragment = chunks.get(hit.chunk_id) if chunks is not None and hit.chunk_id is not None else None
        if fragment is not None and (
            RankedHit.from_corpus_chunk(fragment, hit.score) != hit
            or fragment.get("pdf_sha256") != doc.get("sha256")
        ):
            raise ValueError(f"ID или источник выгрузки не соответствует рангу {hit.chunk_id}")
        if hit.kind == "verified_table_row":
            if fragment is None or fragment["text_source"] != "visually_transcribed_from_pdf":
                raise ValueError("Проверенную строку нужно получить из выгрузки corpus_rag")
            text = fragment["text"]
        elif hit.start is not None:
            text = text[hit.start:hit.end]
            if fragment is not None and fragment["text"] != text:
                raise ValueError("Текст чанка расходится с оригинальным v2")
        result.append({
            **asdict(hit), "page_id": page.page_id, "rank": rank, "method": method,
            "source_text": text, "start_char": hit.start, "end_char": hit.end,
            "pdf_url": doc.get("drive_url") or doc.get("source_url"),
            "pdf_filename": doc.get("filename"), "pdf_sha256": doc.get("sha256"),
            "model": doc.get("model"), "category": doc.get("category"),
            "brand": doc.get("brand"), "applicability": doc.get("applicability", "unverified"),
            "corpus_revision": corpus_revision,
            "text_source": fragment["text_source"] if fragment is not None else None,
            "table_num": fragment.get("table_num") if fragment is not None else None,
            "table_row": fragment.get("table_row") if fragment is not None else None,
            "chunking": dict(chunking or {}) if hit.start is not None else None,
        })
    return result
