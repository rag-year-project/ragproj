"""Re-score the same six physical pages using global corpus statistics, then fuse."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from yearproj.retrieval.staged_retrieval import Query

from .adapters import backend
from .engine import inputs
from .fusion import fuse
from .inputs import ROOT, bank, encode, index, read, write
from .metrics import score_at_cutoffs


def text_scores(method, queries, allowed):
    engine = backend(method)
    rows = []
    for q in queries:
        start = perf_counter()
        if method == "e5":
            hits = engine.dense.search_pages(q["question"], top_k=4969)
        else:
            hits = engine.lexical.search(
                Query(q["question"]), replace(engine.plan, mode="soft"), top_k=4969
            ).pages
        selected = [
            {"doc_id": h.doc_id, "page_num": h.page_num, "score": float(h.score)}
            for h in hits
            if (h.doc_id, h.page_num) in allowed
        ]
        rows.append(
            {
                "id": q["id"],
                "hits": selected,
                "retrieval_ms": 1000 * (perf_counter() - start),
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    spec = json.loads((ROOT / "reports/cp5/final/pilot.json").read_bytes())
    _, pages, queries = inputs(args.root / "end_to_end-common")
    scope = {(pages[k]["doc_id"], pages[k]["page_num"]) for k in spec["page_ids"]}
    ids = spec["query_ids"]
    ordered = [queries[k] for k in ids]
    results = {}
    for method in ["bm25", "tfidf", "e5", "colpali", "colqwen"]:
        if method.startswith("col"):
            raw = read(args.root / method / "hits.jsonl")
        else:
            raw = text_scores(method, ordered, scope)
            write(args.output / f"{method}.jsonl", raw)
        results[method] = {k: r["hits"] for k, r in index(raw).items()}
        if set(results[method]) != set(ids) or any(
            (h["doc_id"], h["page_num"]) not in scope
            for r in results[method].values()
            for h in r
        ):
            raise ValueError(method)
    for left in ["bm25", "e5"]:
        for right in ["colpali", "colqwen"]:
            for mode in ["rrf", "normalized"]:
                for w in [0.25, 0.5, 0.75]:
                    for depth in [1, 3, 6]:
                        results[f"{left}+{right}:{mode}:{w}:{depth}"] = {
                            k: fuse(
                                results[left][k],
                                results[right][k],
                                weight=w,
                                depth=depth,
                                method=mode,
                            )
                            for k in ids
                        }
    gold = index(bank("visual"))
    summary = {}
    for name, preds in results.items():
        scores = [score_at_cutoffs(gold[k], {"id": k, "hits": preds[k]}) for k in ids]
        summary[name] = {
            "n": len(ids),
            **{
                m: sum(r[m] for r in scores) / len(ids)
                for m in [
                    "cer@1",
                    "cer@5",
                    "cer@10",
                    "recall@1",
                    "recall@5",
                    "recall@10",
                    "ndcg@10",
                    "mrr@10",
                ]
            },
        }
    (args.output / "scores.json").write_text(encode(summary) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
