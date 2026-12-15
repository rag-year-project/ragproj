"""Measure compact prompt citations against the stock PR #13 serialization."""

import argparse
import csv
import json
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import yearproj.context.context_builder as cb


def compact(evidence):
    """IDs are local to the final prompt; full metadata lives in ContextResult."""
    return "\n".join(
        json.dumps(
            {
                "source_text": item.source_text,
                "sources": [
                    [
                        f"E{i}.{j}",
                        src.hit.doc_id,
                        src.hit.page_num,
                        src.model,
                        src.applicability,
                        src.hit.kind,
                    ]
                    for j, src in enumerate(item.sources, 1)
                ],
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
        for i, item in enumerate(evidence, 1)
    )


def verify(result, budget):
    assert len(result.text.encode("utf-8")) == result.token_count <= budget
    rows = [json.loads(line) for line in result.text.split("\n") if line]
    assert len(rows) == len(result.evidence)
    for i, (row, item) in enumerate(zip(rows, result.evidence, strict=True), 1):
        assert row["source_text"] == item.source_text
        assert len(row["sources"]) == len(item.sources)
        for j, (source, original) in enumerate(
            zip(row["sources"], item.sources, strict=True), 1
        ):
            assert source == [
                f"E{i}.{j}",
                original.hit.doc_id,
                original.hit.page_num,
                original.model,
                original.applicability,
                original.hit.kind,
            ]
            assert original.hit.chunk_id and original.pdf_sha256 and original.pdf_url


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--chunks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--dense-archive", type=Path, help="Optional archived E5 Q3 runs from PR #14"
    )
    args = parser.parse_args()
    args.repo = args.repo.resolve()
    sys.path.insert(0, str(args.repo / "scripts"))
    from evaluate_checkpoint3 import _gold, _predictions
    from regrade_lexical_pilot import _approved_gold

    from yearproj.evaluation.evaluation_pipeline import RankedRun, evaluate
    from yearproj.retrieval.retrieval_contract import RankedHit, unique_pages
    from yearproj.retrieval.staged_retrieval import Query

    builder = cb.ContextBuilder.from_export(args.chunks)
    with (args.repo / "data/meta/lexical_v3/query_scenarios.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        queries = {
            row["q_id"]: Query(row["q3"], row["brand"], row["category"])
            for row in csv.DictReader(stream)
        }
    predictions = args.repo / "reports/lexical_v3/query_results.jsonl.gz"
    results = {}
    diagnostics = {}
    mapping_checks = 0
    families = {
        family: _predictions(predictions, family, "Final", "Q3", "pilot")
        for family in ("bm25", "tfidf")
    }
    dense_path = args.dense_archive
    if dense_path is not None:
        import hashlib

        archive = json.loads(dense_path.read_text(encoding="utf-8"))
        with args.chunks.open("rb") as stream:
            assert (
                hashlib.file_digest(stream, "sha256").hexdigest()
                == archive["metadata"]["chunks_sha256"]
            )
        dense = archive["models"]["e5"]["routed-bm25"]
        assert not dense["oracle"]
        families["e5-routed"] = [
            RankedRun(
                qid,
                tuple(RankedHit(**hit) for hit in row["hits"]),
                tuple(row["manuals"]) if row["manuals"] is not None else None,
                frozenset(row["effective_scope"]),
            )
            for qid, row in dense["rankings"].items()
        ]
    for family, original_runs in families.items():
        assert not any(run.oracle for run in original_runs)
        for run in original_runs:
            query = queries[run.q_id]
            pages = set(unique_pages(run.hits)[:10])
            hits = tuple(hit for hit in run.hits if hit.key in pages)
            raw = builder.build(query, hits, method=family, token_budget=10**9)
            # Same evidence, isolate the serialization overhead before applying a cap.
            reduced = compact(raw.evidence)
            diagnostics.setdefault(family, {})[run.q_id] = {
                "stock_bytes_same_evidence": raw.token_count,
                "compact_bytes_same_evidence": len(reduced.encode("utf-8")),
            }
            for budget in (8192, 16384, 32768):
                baseline = builder.build(
                    query, hits, method=family, token_budget=budget
                )
                with patch.object(cb, "_render", compact):
                    candidate = builder.build(
                        query, hits, method=family, token_budget=budget
                    )
                verify(candidate, budget)
                mapping_checks += sum(len(item.sources) for item in candidate.evidence)
                for label, result in (("stock", baseline), ("compact", candidate)):
                    kept = tuple(
                        source.hit
                        for item in result.evidence
                        for source in item.sources
                    )
                    key = f"{family}/{budget}/{label}"
                    values = results.setdefault(key, {"runs": [], "queries": {}})
                    values["runs"].append(replace(run, hits=kept, latency_ms=None))
                    values["queries"][run.q_id] = {
                        "bytes": result.token_count,
                        "chunks": len(kept),
                        "chunk_ids": [hit.chunk_id for hit in kept],
                        "pages": [list(page) for page in unique_pages(kept)],
                        "limits": result.limits,
                    }

    dataset, answers = _approved_gold()
    gold = _gold(dataset, answers, draft=False)
    reference_ids = {row.q_id for row in gold}
    for values in results.values():
        values["metrics"] = evaluate(
            [run for run in values.pop("runs") if run.q_id in reference_ids], gold
        )
    metadata = {
        "gold_version": dataset["version"],
        "note": "Q3 pilot, budgets are UTF-8 bytes, page coverage is not answer correctness.",
        "compact_source_fields": [
            "citation",
            "doc_id",
            "page_num",
            "model",
            "applicability",
            "kind",
        ],
        "checked_compact_citation_instances": mapping_checks,
        "serialization": diagnostics,
        "runs": results,
    }
    args.output.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
