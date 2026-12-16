"""Fixed-budget manual diversification after BM25; no new model or gold inputs."""
import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

from run import evaluate, load_csv, paired, summarize
from yearproj.retrieval.rag_retrieval import RetrievalBackend
from yearproj.retrieval.staged_retrieval import Query


def diversify(keys, cap, prefix=0, k=10):
    picked, deferred = list(keys[:prefix]), []
    counts = Counter(d for d, _ in picked)
    for key in keys[prefix:]:
        doc, _ = key
        if counts[doc] < cap:
            picked.append(key)
            counts[doc] += 1
        else:
            deferred.append(key)
        if len(picked) == k:
            return picked
    return (picked + deferred)[:k]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    base = RetrievalBackend.load("bm25", args.corpus, chunks=args.corpus / "chunks.jsonl")
    runset = json.loads((args.inputs / "depth_results.json").read_bytes()) if (args.inputs / "depth_results.json").exists() else None
    depth_results = {r["id"]: r for r in runset["per_query"]["cp3"]} if runset else {}
    gold = [r for r in load_csv(args.inputs / "review_template.csv") if r["stage"] in {"ai_approved", "ai_corrected"}]
    assert len(gold) == len({r["id"] for r in gold}) == 169
    rows = []
    for row in gold:
        sets = [{(row["doc"], p) for p in group} for group in json.loads(row["page_sets"])]
        runs = {}
        for depth in (5, 10):
            backend = replace(base, plan=replace(base.plan, depth=depth))
            found = backend.search(Query(text=row["question"]), top_k=50)
            keys = [(h.doc_id, h.page_num) for h in found.hits]
            assert len(keys) == len(set(keys))
            if depth_results:
                assert [f"{d}/{p}" for d, p in keys[:10]] == depth_results[row["id"]]["runs"][f"d{depth}"]["pages"]
            ranked = {"plain": keys[:10], **{f"cap{cap}": diversify(keys, cap) for cap in (2, 3, 5)},
                      "keep3_cap3": diversify(keys, 3, prefix=3)}
            for name, shortlist in ranked.items():
                assert len(shortlist) == min(len(keys), 10) and set(shortlist) <= set(keys)
                runs[f"d{depth}_{name}"] = {
                    "pages": [f"{d}/{p}" for d, p in shortlist],
                    "admitted": row["doc"] in found.effective_scope,
                    "returned_manuals": len({d for d, _ in shortlist}), "ms": 0.0,
                    **evaluate(sets, shortlist),
                }
        rows.append({"id": row["id"], "doc": row["doc"], "split": row["split"], "runs": runs})
    summary = {}
    for split in ("development", "validation"):
        group = [r for r in rows if r["split"] == split]
        summary[split] = {}
        for depth in (5, 10):
            variants = [f"d{depth}_{v}" for v in ("plain", "cap2", "cap3", "cap5", "keep3_cap3")]
            metrics = summarize(group, variants)
            for k, v in metrics.items():
                v.pop("ms_median")
                v["mean_distinct_manuals_in_top10"] = sum(r["runs"][k]["returned_manuals"] for r in group) / len(group)
            summary[split][f"d{depth}"] = {
                "metrics": metrics,
                "paired": {v: paired(group, variants[0], v) for v in variants[1:]},
            }
    args.out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
