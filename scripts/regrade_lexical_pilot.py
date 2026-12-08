"""Сравнить версии разметки на неизменной архивной выдаче финальных Q3."""

import argparse
import csv
import json
from pathlib import Path

from evaluate_checkpoint3 import _gold, _predictions

from yearproj.evaluation_pipeline import evaluate

ROOT = Path(__file__).resolve().parents[1]
METRICS = (
    "page_recall_1", "page_recall_5", "page_recall_10", "page_rr_10",
    "doc_hit_5", "complete_evidence_10", "full_miss_count_10", "full_known_gold_count_10",
)


def _write_csv(path: Path, rows: list[dict]) -> None:
    """Записать отчёт; пустое поле в CSV обозначает неопределённую метрику."""
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Сохранить макрометрики трёх срезов и изменение по каждому вопросу."""
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--output-dir", type=Path, required=True)
    output = args.parse_args().output_dir
    output.mkdir(parents=True, exist_ok=True)

    gold = json.loads((ROOT / "data/meta/lexical_gold_v2/pilot.json").read_bytes())
    answers = json.loads((ROOT / "data/meta/rag_answer_gold/pilot_proposed.json").read_bytes())
    historical_ids = {q["q_id"] for q in gold["questions"] if q["historical_status"] == "confirmed"}
    predictions = ROOT / "reports/lexical_v3/query_results.jsonl.gz"
    summary_rows, individual_rows = [], []
    for family in ("bm25", "tfidf"):
        runs = _predictions(predictions, family, "Final", "Q3", "pilot")
        per_question = {}
        for label, draft, same_questions in (
            ("gold_v1", False, True),
            ("gold_v2_draft_same_14", True, True),
            ("gold_v2_draft_all_15", True, False),
        ):
            references = _gold(gold, answers, draft=draft)
            selected = [item for item in references if not same_questions or item.q_id in historical_ids]
            ids = {item.q_id for item in selected}
            report = evaluate([run for run in runs if run.q_id in ids], selected, allow_proposed=draft)
            measures = report["summary"]
            per_question[label] = report["per_question"]
            summary_rows.append({
                "family": family, "annotation": label, "questions": len(ids),
                "page_judged": measures["denominators"]["page_recall_10"],
                "evidence_judged": measures["denominators"]["complete_evidence_10"],
                **{key: measures[key] for key in METRICS},
            })
        for q_id in sorted(per_question["gold_v2_draft_all_15"], key=int):
            row = {"family": family, "q_id": q_id}
            for label, scores in per_question.items():
                for metric in ("page_recall_10", "complete_evidence_10"):
                    value = scores.get(q_id, {}).get(metric)
                    row[f"{label}_{metric}"] = int(value) if isinstance(value, bool) else value
            before = row["gold_v1_page_recall_10"]
            after = row["gold_v2_draft_same_14_page_recall_10"]
            row["delta_recall_10_same_14"] = after - before if before is not None and after is not None else None
            individual_rows.append(row)
    _write_csv(output / "pilot_regrade.csv", summary_rows)
    _write_csv(output / "pilot_regrade_per_question.csv", individual_rows)


if __name__ == "__main__":
    main()
