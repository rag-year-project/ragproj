"""Суммировать фактические прогоны генерации без оценок качества из статуса."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--judge-input", type=Path)
    args = parser.parse_args()
    cases = defaultdict(list)
    seen = set()
    judge_rows = []
    for path in sorted(args.runs.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line:
                continue
            row = json.loads(line)
            split = row["split"] or "live"
            outcome = row.get("response")
            error = row.get("technical_error")
            if outcome and error:
                raise ValueError(
                    "Один запрос не может быть одновременно принятым и ошибочным"
                )
            case_key = row["config"], split, row["q_id"] or row["question"]
            if case_key in seen:
                raise ValueError(f"Повтор результата {case_key!r}")
            seen.add(case_key)
            diagnostic = bool(row.get("diagnostic_only"))
            cases[row["config"], split, diagnostic].append(row)
            if (
                row["q_id"]
                and split in {"gold_v2", "development", "validation"}
                and not diagnostic
            ):
                if row["config"] == "extractive-open" and not row.get("generation_mode"):
                    # На раннем extractive-прогоне записан общий контекст, а не сокращённый вход модели.
                    row = {**row, "contexts": [], "context_trace_unavailable": True}
                judge_rows.append(row)
    output = []
    for (config, split, diagnostic), rows in sorted(cases.items()):
        timings = defaultdict(list)
        for row in rows:
            for name, value in row.get("timings_ms", {}).items():
                timings[name].append(value)
        tokens = {}
        for field in ("prompt_tokens", "completion_tokens"):
            values = [row[field] for row in rows if row.get(field) is not None]
            tokens[field] = {
                "median": median(values) if values else None,
                "n": len(values),
            }
        output.append(
            {
                "config": config,
                "split": split,
                "diagnostic_only": diagnostic,
                "queries": len(rows),
                "response_status": Counter(
                    row["response"]["status"] for row in rows if row["response"]
                ),
                "technical_error": Counter(
                    row["technical_error"]["type"]
                    for row in rows
                    if row["technical_error"]
                ),
                "ungrounded_outputs": sum("ungrounded_output" in row for row in rows),
                "latency_ms_p50": {
                    name: median(values) for name, values in timings.items()
                },
                "tokens": tokens,
            }
        )
    args.output.write_text(
        json.dumps({"groups": output}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if args.judge_input:
        args.judge_input.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in judge_rows),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
