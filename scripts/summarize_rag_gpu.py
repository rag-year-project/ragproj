"""Собрать статусы, охват контекста и очередь из открытых GPU-журналов."""

import argparse
import json
from pathlib import Path
from statistics import median

from evaluate_rag_answers import case_id, expert_row, read_jsonl, validate_cases
from summarize_rag_stabilization import run_summary

ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / "data/meta/benchmark_pilot_v1/development_validation.jsonl"
HISTORY = ROOT / "reports/rag_stabilization/expert_recheck.jsonl"


def budget_summary(report: dict) -> list[dict]:
    summaries = []
    for strategy in ("C1", "C3"):
        rows = [
            row
            for row in report["results"]
            if row["format"] == "compact" and row["strategy"] == strategy
        ]
        if not rows:
            continue
        gold = [row for row in rows if row["dataset"] == "gold_v2"]
        summaries.append(
            {
                "model": report["model"],
                "window": report["context_window"],
                "output": report["reserved_output_tokens"],
                "strategy": strategy,
                "gold_page_cer_n": sum(row["confirmed_cer_10"] for row in gold),
                "gold_n": len(gold),
                "ranked_pages_retained": sum(
                    row["retained_ranked_pages"] for row in rows
                ),
                "ranked_pages": sum(row["ranked_pages"] for row in rows),
                "anchors_retained": sum(row["selected_anchors"] for row in rows),
                "anchors": sum(row["expected_anchors"] for row in rows),
                "anchored_groups_retained": sum(
                    row["retained_fully_anchored_groups"] for row in rows
                ),
                "anchored_groups": sum(row["fully_anchored_groups"] for row in rows),
                "prompt_tokens_p50": median(row["prompt_tokens"] for row in rows),
            }
        )
    return summaries


def page_group_coverage(row: dict, reference: dict) -> dict:
    groups = [
        {(source["doc_id"], source["page_num"]) for source in group}
        for group in reference.get("evidence_sets") or ()
        if group
    ]
    ranked = {(hit["doc_id"], hit["page_num"]) for hit in row.get("hits", ())}
    shown = {tuple(page) for page in row.get("context_pages", ())}
    return {
        "labeled_page_group_count": len(groups),
        "labeled_full_group_in_ranks": any(group <= ranked for group in groups)
        if groups
        else None,
        "labeled_full_group_in_context": any(group <= shown for group in groups)
        if groups
        else None,
    }


def review_candidate(row: dict, bank: dict) -> dict:
    item = expert_row(row)
    claims = (row["response"] or {}).get("claims", [])
    item["citations"] = [
        {"claim_index": index, **citation}
        for index, claim in enumerate(claims)
        for citation in claim["citations"]
    ]
    item["context_pages"] = row.get("context_pages", [])
    if row["q_id"] in bank:
        item["provisional_page_coverage"] = page_group_coverage(row, bank[row["q_id"]])
    item["attempts"] = row.get("attempts", [])
    if row["technical_error"]:
        issue = "technical_failure"
        rationale = row["technical_error"]["message"]
    elif not claims and row.get("expected_outcome") == "answerable":
        issue = "review_abstention_or_missing_evidence"
        rationale = "Сверить этот статус с достаточностью переданного контекста и применимостью."
    else:
        issue = "review_support_completeness_and_applicability"
        rationale = (
            "Проверить факты, полноту, привязку к источнику и применимость к модели."
        )
    item["proposal"] = {
        "provenance": "diagnostic_unapproved",
        "issue": issue,
        "rationale": rationale,
    }
    return item


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--judge-configuration",
        action="append",
        default=[],
        help="Точный config рабочего журнала для RAGAS. Можно повторить.",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    bank = {row["id"]: row for row in read_jsonl(BANK)}
    budgets = [
        result
        for path in sorted(args.runs.rglob("token_budget_study.json"))
        for result in budget_summary(json.loads(path.read_bytes()))
    ]
    runs, all_rows, working = [], [], []
    for path in sorted(args.runs.rglob("*.jsonl")):
        if path.name not in {"oracle.jsonl", "working.jsonl"}:
            continue
        rows = read_jsonl(path)
        if not rows:
            continue
        validate_cases(rows)
        first = rows[0]
        if path.stem == "working":
            if any(
                row["q_id"] not in bank or row["split"] != bank[row["q_id"]]["split"]
                for row in rows
            ):
                raise ValueError(
                    f"{path}: запись вне открытого банка или неправильный split"
                )
            working.extend(rows)
        all_rows.extend(rows)
        summary = run_summary(rows)
        statuses = summary["response_statuses"]
        runs.append(
            {
                "configuration": first["config"],
                "phase": path.stem,
                "model": first["model"],
                "strategy": first["strategy"],
                "window": first["context_window"],
                "output": first["max_output_tokens"],
                "prompt": first["prompt"],
                "decoding": first["decoding"],
                "repair": first["repair_enabled"],
                "questions": len(rows),
                "technical_failures": summary["end_to_end_technical_failures"],
                "answered": statuses.get("answered", 0),
                "partial": statuses.get("partial", 0),
                "clarification": statuses.get("needs_clarification", 0),
                "refused": statuses.get("insufficient_evidence", 0),
                "technical_types": summary["technical_types"],
                "completion_tokens_p50": summary["completion_tokens"]["p50"],
                "generation_ms_p50": summary["latency_ms"]["generation"]["p50"],
                "diagnostic_repairs_with_accepted_second_attempt": sum(
                    bool(row["response"]) and len(row.get("attempts", ())) == 2
                    for row in rows
                ),
            }
        )

    validate_cases(all_rows)
    judge_rows = [
        {**row, "visual_required": bank[row["q_id"]].get("visual_required")}
        for row in working
        if row["config"] in args.judge_configuration
    ]
    observed = {row["q_id"] for row in working}
    by_status = {}
    for row in all_rows:
        key = (
            "oracle" if row.get("diagnostic_only") else "working",
            (row["response"] or {}).get("status") or "technical_failure",
        )
        by_status.setdefault(key, row)
    selected = {case_id(row): row for row in by_status.values()}
    for row in all_rows:
        if row["prompt"] == "fragments-id-v1" and row["response"]:
            selected.setdefault(case_id(row), row)
    history = [
        row
        for row in read_jsonl(HISTORY)
        if (row["configuration"], row["q_id"])
        in {
            ("G1-gold", "5"),
            ("extractive-open", "PB-N65-3"),
            ("G5-open", "PB-L028"),
        }
    ]
    write_jsonl(
        args.out / "expert_queue.jsonl",
        [review_candidate(row, bank) for row in selected.values()] + history,
    )
    missing = set(args.judge_configuration) - {row["config"] for row in judge_rows}
    if missing:
        raise ValueError(f"Нет рабочих журналов: {', '.join(sorted(missing))}")
    if judge_rows:
        write_jsonl(args.out / "judge_input.jsonl", judge_rows)
    report = {
        "token_budgets": budgets,
        "diagnostic_runs": runs,
        "working_page_group_coverage": [
            {
                "configuration": row["config"],
                "q_id": row["q_id"],
                **page_group_coverage(row, bank[row["q_id"]]),
            }
            for row in working
        ],
        "open_progress_all_configurations": {
            "questions_total": len(bank),
            "questions_attempted": len(observed),
            "questions_not_started": sorted(bank.keys() - observed),
        },
        "judge_configuration": args.judge_configuration,
        "judge_input_cases": len(judge_rows),
    }
    (args.out / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    main()
