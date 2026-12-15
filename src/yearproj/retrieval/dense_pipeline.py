"""Подключение постраничного dense-поиска к корпусу и маршрутизации PR №12."""

import json
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import Literal

from yearproj.corpus.corpus_loader import Corpus, Page, load_corpus
from yearproj.evaluation.retrieval_metrics import PageKey

from .dense_retrieval import CORPUS_V2_SHA256, DenseRetriever, sha256_file
from .lexical_preprocessing import TextFeatures
from .retrieval_contract import RankedHit, search_external
from .staged_retrieval import (
    Query,
    SearchPlan,
    StagedRetriever,
    aggregate_pages,
    content_query,
)

SearchMode = Literal["global", "routed-bm25", "semantic-maxp"]


def eligible_pages(corpus: Corpus, chunks_path: Path) -> tuple[Page, ...]:
    """Восстановить постраничный набор из текстовых чанков PR №11.

    Табличные строки служат доказательствами и не расширяют набор
    постраничного поиска. Порядок задаёт канонический JSONL.
    """
    pages = {(p.doc_id, p.page_num): p for p in corpus.pages}
    eligible: set[PageKey] = set()
    with chunks_path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["kind"] != "page_text":
                continue
            key = row["doc_id"], row["page_num"]
            start, end = row["start_char"], row["end_char"]
            if (type(key[1]) is not int or key not in pages or pages[key].page_id != row["page_id"]
                    or type(start) is not int or type(end) is not int
                    or not 0 <= start < end <= len(pages[key].text)
                    or pages[key].text[start:end] != row["text"] or not row["text"].strip()):
                raise ValueError(f"Текстовый чанк не соответствует странице v2: {key}")
            eligible.add(key)
    if not eligible:
        raise ValueError("В выгрузке PR №11 отсутствуют текстовые страницы")
    return tuple(page for key, page in pages.items() if key in eligible)


def load_dense_corpus(root: Path, chunks: Path) -> tuple[Corpus, tuple[Page, ...], str]:
    """Проверить канонический выпуск и получить единый индексируемый набор."""
    manifest = root / "v2/corpus_manifest.json"
    pages = root / "v2/corpus_pages.jsonl"
    digest = sha256_file(pages)
    if digest != CORPUS_V2_SHA256:
        raise ValueError("Нужен канонический текстовый корпус v2")
    corpus = load_corpus(manifest, pages)
    eligible = eligible_pages(corpus, chunks)
    if len(eligible) != 4969 or any(page.doc_id == "MAN-19" for page in eligible):
        raise ValueError("Неполная выгрузка PR №11 или в ней не исключён MAN-19")
    return corpus, eligible, digest


def archived_bm25_plan(path: Path) -> tuple[SearchPlan, TextFeatures, dict]:
    """Восстановить BM25 из артефакта части 2 без подбора настроек."""
    with path.open(encoding="utf-8") as stream:
        selected = json.load(stream)["selected"]["bm25"]
    plan = SearchPlan(**selected["plan"])
    if (selected["analyzer"] != "chars" or plan.first != "maxp"
            or plan.mode != "hard" or plan.depth != 5):
        raise ValueError("Конфигурация отличается от закреплённого финала BM25 Q3")
    return plan, TextFeatures(ngrams="chars"), selected["parameters"]


@dataclass(frozen=True)
class DenseRun:
    """Ранжирование и трассировка области, общие для обеих моделей."""

    hits: tuple[RankedHit, ...]
    manuals: tuple[str, ...] | None
    effective_scope: frozenset[str]
    model_status: str
    clarification: str
    latency_ms: float


def retrieve(dense: DenseRetriever, query: Query, *, mode: SearchMode, top_k: int,
             lexical: StagedRetriever | None = None, plan: SearchPlan | None = None) -> DenseRun:
    """Выполнить рабочий поиск без входов Gold или режима Oracle."""
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k должен быть положительным целым")
    if mode not in {"global", "routed-bm25", "semantic-maxp"}:
        raise ValueError("Неизвестный рабочий режим поиска")
    start = perf_counter()
    if mode == "routed-bm25":
        if lexical is None or plan is None:
            raise ValueError("Routed BM25 требует закреплённый документный ретривер")
        routed = replace(query, text=content_query(query.text, query.brand, query.category))
        selection = lexical.rank_documents(routed, plan)
        hits, scope = search_external(dense, query, selection, top_k=top_k)
        return DenseRun(hits, tuple(item.doc_id for item in selection.manuals), scope,
                        selection.model_status, selection.clarification, (perf_counter() - start) * 1000)

    pages = dense.index.corpus.pages
    ranked = dense.search_pages(query.text, top_k=len(pages))
    # aggregate_pages получает полный список, уже отсортированный по cosine.
    manuals = tuple(aggregate_pages(ranked, top_n=1))
    scope = frozenset(page.doc_id for page in pages)
    if mode == "semantic-maxp":
        scope = frozenset(manuals[:5])
        ranked = [row for row in ranked if row.doc_id in scope]
    hits = tuple(RankedHit(row.doc_id, row.page_num, row.score, row.page_id) for row in ranked[:top_k])
    return DenseRun(hits, manuals, scope, "", "", (perf_counter() - start) * 1000)


def diagnostic_oracle(dense: DenseRetriever, query: Query, *,
                      gold_docs: frozenset[str], top_k: int) -> DenseRun:
    """Диагностировать поиск страниц в явно заданной эталонной области."""
    start = perf_counter()
    hits = dense.search(query, allowed_docs=gold_docs, top_k=top_k)
    return DenseRun(hits, None, gold_docs, "", "", (perf_counter() - start) * 1000)
