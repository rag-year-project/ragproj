"""Собрать измеренные статусы и сопоставимость контекста без оценки содержимого."""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import median, quantiles

from evaluate_rag_answers import read_jsonl


def distribution(values: list[float]) -> dict:
    """Вернуть p50 и эмпирический p95, показав число доступных измерений."""
    return {
        "n": len(values),
        "p50": median(values) if values else None,
        "p95": quantiles(values, n=20, method="inclusive")[-1]
        if len(values) > 1
        else None,
    }


def run_summary(rows: list[dict]) -> dict:
    statuses = Counter((row["response"] or {}).get("status") for row in rows)
    errors = Counter(
        row["technical_error"]["type"] for row in rows if row["technical_error"]
    )
    return {
        "questions_recorded": len(rows),
        "structurally_valid": sum(
            row["response"] is not None and row["technical_error"] is None
            for row in rows
        ),
        "end_to_end_technical_failures": sum(errors.values()),
        "response_statuses": {k: v for k, v in statuses.items() if k is not None},
        "technical_types": errors,
        "prompt_tokens": distribution(
            [r["prompt_tokens"] for r in rows if r.get("prompt_tokens") is not None]
        ),
        "completion_tokens": distribution(
            [
                r["completion_tokens"]
                for r in rows
                if r.get("completion_tokens") is not None
            ]
        ),
        "latency_ms": {
            phase: distribution(
                [
                    r["timings_ms"][phase]
                    for r in rows
                    if phase in r.get("timings_ms", {})
                ]
            )
            for phase in ("retrieval", "context", "generation", "validation", "total")
        },
        "semantic_quality_requires_review": True,
    }


def _context_digest(row: dict) -> str:
    stable = json.dumps([row.get("context_pages"), row["contexts"]], ensure_ascii=False)
    return sha256(stable.encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--bank", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    files = sorted(
        path
        for path in args.runs.glob("*.jsonl")
        if path.stem == "oracle" or path.stem.startswith(("oracle-", "working-"))
    )
    bank = {row["id"]: row for row in read_jsonl(args.bank)}
    matched = {}
    oracle, working = {}, {}
    open_ids = set()
    for path in files:
        rows = read_jsonl(path)
        if not rows:
            continue
        oracle_rows, working_rows = [], []
        by_modality = defaultdict(list)
        visual_required = []
        for row in rows:
            if row["split"] == "gold_v2":
                oracle_rows.append(row)
                matched.setdefault(row["q_id"], {})[path.stem] = _context_digest(row)
            else:
                metadata = bank[row["q_id"]]
                working_rows.append(row)
                open_ids.add(row["q_id"])
                by_modality[metadata["modality"]].append(row)
                if metadata["visual_required"]:
                    visual_required.append(row)
        if oracle_rows:
            oracle[path.stem] = run_summary(oracle_rows)
        if working_rows:
            working[path.stem] = {
                "aggregate": run_summary(working_rows),
                "by_modality": {
                    modality: run_summary(group)
                    for modality, group in by_modality.items()
                },
                "visual_required": run_summary(visual_required),
            }
    report = {
        "oracle": {
            "configurations": oracle,
            "identical_context_by_question": {
                qid: {
                    "configurations": len(digests),
                    "same_evidence": len(set(digests.values())) == 1,
                }
                for qid, digests in matched.items()
            },
        },
        "open_bank": {
            "size": len(bank),
            "by_modality": dict(Counter(row["modality"] for row in bank.values())),
            "visual_required": sum(
                bool(row["visual_required"]) for row in bank.values()
            ),
            "with_new_generation_record": len(open_ids),
            "without_new_generation_record": len(bank) - len(open_ids),
            "configurations": working,
        },
    }
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
