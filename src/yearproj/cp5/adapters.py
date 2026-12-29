"""Адаптеры рангов. Эталонный документ видит только Oracle."""

import gzip
import json
from dataclasses import replace
from time import perf_counter

from yearproj.config import CORPUS_DIR
from yearproj.retrieval.dense_pipeline import diagnostic_oracle, retrieve
from yearproj.retrieval.rag_retrieval import RetrievalBackend
from yearproj.retrieval.staged_retrieval import Query

from .inputs import ARCHIVE, CHUNKS, ROOT, SNAPSHOT, digest, index

MODES = {"bm25": "routed", "tfidf": "end_to_end", "e5": "routed"}


def replay(rows: list[dict], method: str) -> list[dict]:
    wanted = index(rows)
    results = []
    with gzip.open(ARCHIVE / "open_rankings.jsonl.gz", "rb") as stream:
        for record in map(json.loads, stream):
            if record["method"] != method or record["id"] not in wanted:
                continue
            row = wanted[record["id"]]
            if (
                record["query"]
                != {"text": row["question"], "brand": "", "category": "", "model": ""}
                or record["split"] != row["split"]
            ):
                raise ValueError(f"Архив не соответствует запросу {row['id']}")
            results.append(
                {
                    "id": row["id"],
                    "hits": record["hits"],
                    "document_hits": record["manual_ids"],
                    "scope": sorted(record["effective_scope"]),
                    "retrieval_ms": record["latency_ms"],
                }
            )
    by_id = index(results)
    return [by_id[r["id"]] for r in rows]


E5_INDEX = ROOT / "data/processed/corpus_page_embeddings_v2.npz"


def backend(method: str) -> RetrievalBackend:
    if method == "e5":
        if (
            digest(E5_INDEX)
            != json.loads((ARCHIVE / "open_rankings_manifest.json").read_bytes())[
                "e5_index_sha256"
            ]
        ):
            raise ValueError("Нужен закреплённый индекс E5")
        engine = RetrievalBackend.load(
            "e5",
            CORPUS_DIR,
            expanded_snapshot=SNAPSHOT,
            chunks=CHUNKS,
            e5_index=E5_INDEX,
        )
        if engine.dense is None:
            raise ValueError("Нет E5")
        engine.dense.encoder.offline = True
        return engine
    return RetrievalBackend.load(
        method, CORPUS_DIR, expanded_snapshot=SNAPSHOT, chunks=CHUNKS
    )


def search(
    engine: RetrievalBackend, question: str, mode: str, oracle: str | None = None
) -> dict:
    if mode not in {"oracle", "routed", "end_to_end"} or (mode == "oracle") != (
        oracle is not None
    ):
        raise ValueError("Недопустимый режим или утечка эталонного MAN")
    query = Query(question)
    start = perf_counter()
    if mode == MODES[engine.method]:
        run = engine.search(query, top_k=10)
        hits, manuals, scope = run.hits, run.manual_ids, run.effective_scope
    elif engine.method == "e5":
        if engine.dense is None:
            raise ValueError("Нет E5")
        dense = (
            diagnostic_oracle(
                engine.dense, query, gold_docs=frozenset([oracle]), top_k=10
            )
            if oracle
            else retrieve(engine.dense, query, mode="global", top_k=10)
        )
        hits, manuals, scope = dense.hits, dense.manuals or (), dense.effective_scope
    else:
        plan = replace(engine.plan, mode="hard" if mode == "routed" else "soft")
        result = engine.lexical.search(
            query, plan, top_k=10, forced_scope=frozenset([oracle]) if oracle else None
        )
        hits = result.pages
        manuals = [m.doc_id for m in result.manuals]
        scope = result.effective_page_scope
    latency = 1000 * (perf_counter() - start)
    out = {
        "hits": [
            {"doc_id": h.doc_id, "page_num": h.page_num, "score": float(h.score)}
            for h in hits
        ],
        "scope": sorted(scope),
        "retrieval_ms": latency,
    }
    if not oracle:
        out["document_hits"] = list(manuals)
    return out


def run(engine: RetrievalBackend, rows: list[dict], mode: str) -> list[dict]:
    return [
        dict(
            id=r["id"],
            **search(
                engine, r["question"], mode, r["doc_id"] if mode == "oracle" else None
            ),
        )
        for r in rows
    ]
