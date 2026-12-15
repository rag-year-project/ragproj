"""Compare retained context with the approved Gold v2 pilot after selection."""

import argparse
import csv
import json
from dataclasses import asdict, replace
from pathlib import Path

from evaluate_checkpoint3 import _gold, _predictions
from regrade_lexical_pilot import ROOT, _approved_gold

from yearproj.context.context_builder import ContextBuilder
from yearproj.evaluation.evaluation_pipeline import evaluate
from yearproj.retrieval.retrieval_contract import unique_pages
from yearproj.retrieval.staged_retrieval import Query


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--token-budget", type=int, default=8192)
    args = parser.parse_args()
    builder = ContextBuilder.from_export(args.chunks)
    with (ROOT / "data/meta/lexical_v3/query_scenarios.csv").open(
        encoding="utf-8-sig",
        newline="",
    ) as stream:
        queries = {
            row["q_id"]: Query(row["q3"], row["brand"], row["category"])
            for row in csv.DictReader(stream)
        }

    predictions = ROOT / "reports/lexical_v3/query_results.jsonl.gz"
    families = {}
    for family in ("bm25", "tfidf"):
        runs = _predictions(predictions, family, "Final", "Q3", "pilot")
        if any(run.oracle for run in runs):
            raise ValueError("The context benchmark requires non-oracle runs")
        inputs = []
        selected = []
        contexts = {}
        for run in runs:
            pages = set(unique_pages(run.hits)[:10])
            original = replace(
                run, hits=tuple(hit for hit in run.hits if hit.key in pages)
            )
            context = builder.build(
                queries[run.q_id],
                original.hits,
                method=family,
                token_budget=args.token_budget,
            )
            inputs.append(original)
            kept = tuple(
                source.hit for item in context.evidence for source in item.sources
            )
            selected.append(replace(run, hits=kept, latency_ms=None))
            contexts[run.q_id] = asdict(context)
        families[family] = inputs, selected, contexts

    # Gold is read only after the contexts for both retrieval families exist.
    dataset, answers = _approved_gold()
    gold = _gold(dataset, answers, draft=False)
    reference_ids = {row.q_id for row in gold}
    report = {
        "gold_version": dataset["version"],
        "token_budget": args.token_budget,
        "runs": {},
    }
    for family, (inputs, selected, contexts) in families.items():
        report["runs"][family] = {
            "input_pages": evaluate(
                [run for run in inputs if run.q_id in reference_ids], gold
            ),
            "context_pages": evaluate(
                [run for run in selected if run.q_id in reference_ids], gold
            ),
            "contexts": {
                qid: value for qid, value in contexts.items() if qid in reference_ids
            },
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
