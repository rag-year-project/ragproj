"""Replay CP3/CP4 on the released corpus without a model or runtime changes."""
import argparse
import csv
import hashlib
import json
import platform
from collections import Counter
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from yearproj.retrieval.rag_retrieval import RetrievalBackend
from yearproj.retrieval.staged_retrieval import Query, category_key


def load_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def evaluate(sets, keys):
    top = set(keys)
    matches = set().union(*sets) if sets else set()
    return {
        "complete": any(e <= top for e in sets),
        "recall": max((len(e & top) / len(e) for e in sets), default=0.0),
        "rr": next((1 / i for i, key in enumerate(keys, 1) if key in matches), 0.0),
    }


def run(engine, query, sets, doc, *, depth=None, mode=None):
    if depth is not None or mode is not None:
        engine = replace(
            engine,
            plan=replace(
                engine.plan,
                depth=engine.plan.depth if depth is None else depth,
                mode=engine.plan.mode if mode is None else mode,
            ),
        )
    t0 = perf_counter()
    out = engine.search(query, top_k=10)
    took = round((perf_counter() - t0) * 1000, 3)
    keys = [(hit.doc_id, hit.page_num) for hit in out.hits]
    return {
        "ms": took,
        "scope": sorted(out.effective_scope),
        "manuals": list(out.manual_ids[:20]),
        "pages": [f"{d}/{p}" for d, p in keys],
        "status": out.model_status,
        "routing_hint": bool(out.clarification),
        "admitted": doc in out.effective_scope,
        **(evaluate(sets, keys) if sets else {}),
    }


def summarize(rows, variants):
    return {
        variant: {
            "n": len(rows),
            "admitted": sum(row["runs"][variant]["admitted"] for row in rows),
            "complete": sum(row["runs"][variant]["complete"] for row in rows),
            "recall": mean(row["runs"][variant]["recall"] for row in rows),
            "mrr": mean(row["runs"][variant]["rr"] for row in rows),
            "ms_median": median(row["runs"][variant]["ms"] for row in rows),
        }
        for variant in variants
    }


def paired(rows, baseline, variant):
    return {
        "wins": [r["id"] for r in rows if r["runs"][variant]["complete"] and not r["runs"][baseline]["complete"]],
        "losses": [r["id"] for r in rows if r["runs"][baseline]["complete"] and not r["runs"][variant]["complete"]],
        "same_top10": sum(r["runs"][baseline]["pages"] == r["runs"][variant]["pages"] for r in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    engine = RetrievalBackend.load("bm25", args.corpus, chunks=args.corpus / "chunks.jsonl")
    assert engine.plan.depth == 5 and engine.plan.first == "maxp" and engine.plan.mode == "hard"
    files = ("review_template.csv", "per_question.csv", "questions.json", "search.json")
    digests = {name: hashlib.sha256((args.inputs / name).read_bytes()).hexdigest() for name in files}
    archive = {r["id"]: r for r in load_csv(args.inputs / "per_question.csv") if r["method"] == "bm25"}
    gold = [r for r in load_csv(args.inputs / "review_template.csv") if r["stage"] in {"ai_approved", "ai_corrected"}]
    assert len({r["id"] for r in gold}) == 169
    bank = []
    variants = [f"d{d}" for d in (1, 3, 5, 8, 10, 20)] + ["soft5", "flat"]
    for row in gold:
        sets = [{(row["doc"], page) for page in g} for g in json.loads(row["page_sets"])]
        assert all(sets) and sets
        question = Query(text=row["question"])
        runs = {f"d{d}": run(engine, question, sets, row["doc"], depth=d) for d in (1, 3, 5, 8, 10, 20)}
        for mode, name in (("soft", "soft5"), ("flat", "flat")):
            runs[name] = run(engine, question, sets, row["doc"], mode=mode)
        old = archive[row["id"]]
        bank.append({
            "id": row["id"], "doc": row["doc"], "split": row["split"], "modality": row["modality"],
            "runs": runs, "archive_rank_match": runs["d5"]["pages"] == old["top10"].split(),
            "archive_cer_match": runs["d5"]["complete"] == (old["complete_evidence_10"] == "True"),
        })
    bank_metrics = {}
    for split in ("development", "validation"):
        rows = [r for r in bank if r["split"] == split]
        bank_metrics[split] = {
            "summary": summarize(rows, variants),
            "vs_d5": {v: paired(rows, "d5", v) for v in variants if v != "d5"},
            "d10_vs_d20": paired(rows, "d10", "d20"),
            "archived_rank_matches": sum(r["archive_rank_match"] for r in rows),
            "archived_cer_matches": sum(r["archive_cer_match"] for r in rows),
        }

    cp4_source = json.loads((args.inputs / "questions.json").read_bytes())["questions"]
    cp4_archive = {r["id"]: r for r in json.loads((args.inputs / "search.json").read_bytes())["rows"]}
    cp4 = []
    for q in cp4_source:
        fields = Query(**q["query"])
        cases = {
            "full": fields,
            "no_model_field": replace(fields, model=""),
            "text_only": Query(text=fields.text),
        }
        pages = q["groups"]
        for p in pages:
            # CP4 v1 groups are singleton pages required jointly: no alternatives.
            assert len(p) == 1
        sets = [{(q["doc"], g[0]) for g in pages}] if pages else []
        runs = {label: run(engine, query, sets, q["doc"]) for label, query in cases.items()}
        old = [f"{d}/{p}" for d, p in cp4_archive[q["id"]]["ranking"]["pages"]]
        cp4.append({"id": q["id"], "doc": q["doc"], "runs": runs, "archive_rank_match": old == runs["full"]["pages"]})
    cp4_gold = [r for r in cp4 if r["doc"]]
    cp4_metrics = {
        "summary": summarize(cp4_gold, ("full", "no_model_field", "text_only")),
        "vs_full": {v: paired(cp4_gold, "full", v) for v in ("no_model_field", "text_only")},
        "archived_rank_matches": sum(r["archive_rank_match"] for r in cp4),
    }

    # Targeted counterfactual, category metadata only; do not write to corpus.
    doc = "MAN-18"
    source = engine.lexical.release
    assert category_key(source.profiles[doc]["category"]) == category_key("Холодильник")
    patched = dict(source.profiles)
    patched[doc] = {**patched[doc], "category": "Посудомоечная машина"}
    man18 = []
    for row in gold:
        if row["doc"] not in {doc, "MAN-13", "MAN-14"}:
            continue
        category = "Посудомоечная машина"
        query = Query(text=row["question"], brand="Bosch", category=category)
        sets = [{(row["doc"], p) for p in g} for g in json.loads(row["page_sets"])]
        before = run(engine, query, sets, row["doc"])
        try:
            engine.lexical.release = replace(source, profiles=patched)
            after = run(engine, query, sets, row["doc"])
        finally:
            engine.lexical.release = source
        man18.append({"id": row["id"], "doc": row["doc"], "split": row["split"], "runs": {"before": before, "after": after}})
    fridge = Query(text="Как установить температуру холодильного отделения?", brand="Bosch", category="Холодильник")
    fridge_before = run(engine, fridge, [], doc)
    try:
        engine.lexical.release = replace(source, profiles=patched)
        fridge_after = run(engine, fridge, [], doc)
    finally:
        engine.lexical.release = source
    result = {
        "environment": {"python": platform.python_version(), **{p: version(p) for p in ("rank-bm25", "numpy", "scikit-learn", "scipy")}},
        "input_sha256": digests,
        "indexed_pages": engine.lexical.indexed_pages,
        "eligible_manuals": len(engine.lexical.eligible),
        "cp3": bank_metrics, "cp4": cp4_metrics,
        "man18": {"summary": summarize(man18, ("before", "after")), "pairs": paired(man18, "before", "after"),
                  "fridge_control": {"before": fridge_before, "after": fridge_after}, "documents": dict(Counter(r["doc"] for r in man18))},
        "per_query": {"cp3": bank, "cp4": cp4, "man18": man18},
    }
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "per_query"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
