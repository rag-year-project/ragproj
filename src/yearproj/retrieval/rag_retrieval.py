"""Операционные адаптеры закреплённых постраничных ретриверов для RAG."""

import json
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from yearproj.config import LEXICAL_CONFIG

from .dense_encoder import E5, SentenceEncoder
from .dense_pipeline import load_dense_corpus, retrieve
from .dense_retrieval import DenseRetriever, EmbeddingIndex
from .lexical_preprocessing import TextFeatures
from .retrieval_context import exact_model_pattern, model_key
from .retrieval_contract import RankedHit
from .retrieval_v3_data import load_release
from .staged_retrieval import Query, SearchPlan, StagedRetriever, content_query

Method = Literal["bm25", "tfidf", "e5"]


def source_matches_model(requested: str, source: str | None) -> bool:
    """Проверить полный код модели, включая код после торгового названия."""
    known = model_key(requested)
    if not known or not source:
        return False
    if model_key(source) == known:
        return True
    return (
        len(known) >= 4
        and any(ch.isdigit() for ch in known)
        and any(ch.isalpha() for ch in known)
        and bool(
            exact_model_pattern(known).search(
                unicodedata.normalize("NFKC", source).casefold()
            )
        )
    )


@dataclass(frozen=True)
class RetrievalRun:
    """Ранги, область и применимость доступны без подключения оценочного эталона."""

    hits: tuple[RankedHit, ...]
    manual_ids: tuple[str, ...]
    effective_scope: frozenset[str]
    clarification: str
    model_status: str


@dataclass
class RetrievalBackend:
    """Переиспользовать R13, R10 и E5 Routed BM25 без изменения алгоритмов."""

    method: Method
    lexical: StagedRetriever
    plan: SearchPlan
    dense: DenseRetriever | None = None

    @classmethod
    def load(
        cls,
        method: Method,
        release_root: Path,
        *,
        expanded_snapshot: Path | None = None,
        chunks: Path | None = None,
        e5_index: Path | None = None,
        e5_model_dir: Path | None = None,
        plans: Path = LEXICAL_CONFIG,
    ) -> "RetrievalBackend":
        """Прочитать опубликованные настройки и один раз построить рабочие индексы."""
        if method not in {"bm25", "tfidf", "e5"}:
            raise ValueError("Неизвестный ретривер")
        release = load_release(release_root, expanded_snapshot=expanded_snapshot)
        family = "tfidf" if method == "tfidf" else "bm25"
        selected = json.loads(plans.read_bytes())["selected"][family]
        if selected["analyzer"] != "chars":
            raise ValueError("Ожидается закреплённый анализатор chars")
        plan = SearchPlan(**selected["plan"])
        dense = None
        if chunks is not None:
            corpus, eligible, digest = load_dense_corpus(release_root, chunks)
            release = replace(
                release, original=replace(release.original, pages=eligible)
            )
        if method == "e5":
            if chunks is None or e5_index is None:
                raise ValueError("E5 требует проверенный индекс и выгрузку чанков")
            page_map = {(p.doc_id, p.page_num): p for p in corpus.pages}
            keys = frozenset((p.doc_id, p.page_num) for p in eligible)
            index = EmbeddingIndex.load(
                e5_index,
                E5,
                page_map,
                eligible=keys,
                corpus_sha256=digest,
            )
            dense = DenseRetriever(index, SentenceEncoder(E5, model_dir=e5_model_dir))
        lexical = StagedRetriever(
            release,
            family=family,
            analyzer=TextFeatures(ngrams="chars"),
            **selected["parameters"],
        )
        return cls(method, lexical, plan, dense)

    def search(self, query: Query, top_k: int = 10) -> RetrievalRun:
        """Ранжировать корпус по вопросу и только пользовательским полям."""
        if self.dense is not None:
            run = retrieve(
                self.dense,
                query,
                mode="routed-bm25",
                top_k=top_k,
                lexical=self.lexical,
                plan=self.plan,
            )
            return RetrievalRun(
                run.hits,
                run.manuals or (),
                run.effective_scope,
                run.clarification,
                run.model_status,
            )
        routed = replace(
            query, text=content_query(query.text, query.brand, query.category)
        )
        result = self.lexical.search(routed, self.plan, top_k=top_k)
        return RetrievalRun(
            tuple(
                RankedHit(p.doc_id, p.page_num, p.score, p.page_id)
                for p in result.pages
            ),
            tuple(m.doc_id for m in result.manuals),
            result.effective_page_scope or frozenset(),
            result.clarification,
            result.model_status,
        )
