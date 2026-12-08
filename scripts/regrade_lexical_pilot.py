"""Сравнить версии разметки на неизменной архивной выдаче финальных Q3."""

import argparse
import csv
import json
from hashlib import file_digest
from pathlib import Path

from evaluate_checkpoint3 import _gold, _predictions

from yearproj.evaluation_pipeline import evaluate
from yearproj.retrieval_v3_data import verify_checksums

ROOT = Path(__file__).resolve().parents[1]
GOLD_DIR = ROOT / "data/meta/lexical_gold_v2"
APPROVED = GOLD_DIR / "approved_2026-12-08"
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


def _approved_gold() -> tuple[dict, dict]:
    """Прочитать утверждённый выпуск и проверить хеши выпуска и его входов."""
    verify_checksums(APPROVED / "SHA256SUMS")
    provenance = json.loads((APPROVED / "provenance.json").read_bytes())
    for name, expected in provenance["sources_sha256"].items():
        with (ROOT / name).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"SHA-256 входа утверждённого прогона не совпадает: {name}")
    gold = json.loads((APPROVED / "pilot.json").read_bytes())
    answers = json.loads((APPROVED / "answers.json").read_bytes())
    if gold["status"] != "approved" or answers["status"] != "approved":
        raise ValueError("Для официального прогона нужен утверждённый снимок")
    return gold, answers


def main() -> None:
    """Сохранить макрометрики трёх срезов и изменение по каждому вопросу."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--draft", action="store_true", help="Повторить предварительный пересчёт")
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)

    historical = json.loads((GOLD_DIR / "pilot.json").read_bytes())
    historical_ids = {q["q_id"] for q in historical["questions"] if q["historical_status"] == "confirmed"}
    if args.draft:
        gold = historical
        answers = json.loads((ROOT / "data/meta/rag_answer_gold/pilot_proposed.json").read_bytes())
        prefix = "gold_v2_draft"
    else:
        gold, answers = _approved_gold()
        prefix = "gold_v2"
    same_label, all_label = f"{prefix}_same_14", f"{prefix}_all_15"
    updated = _gold(gold, answers, draft=args.draft)
    predictions = ROOT / "reports/lexical_v3/query_results.jsonl.gz"
    summary_rows, individual_rows, denominator_rows = [], [], []
    for family in ("bm25", "tfidf"):
        runs = _predictions(predictions, family, "Final", "Q3", "pilot")
        per_question = {}
        for label, references, draft, same_questions in (
            ("gold_v1", _gold(historical, {}, draft=False), False, True),
            (same_label, updated, args.draft, True),
            (all_label, updated, args.draft, False),
        ):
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
            denominator_rows.extend(
                {"family": family, "annotation": label, "metric": metric, "questions": count}
                for metric, count in measures["denominators"].items()
            )
        for q_id in sorted(per_question[all_label], key=int):
            row = {"family": family, "q_id": q_id}
            for label, scores in per_question.items():
                for metric in ("page_recall_10", "complete_evidence_10"):
                    value = scores.get(q_id, {}).get(metric)
                    row[f"{label}_{metric}"] = int(value) if isinstance(value, bool) else value
            before = row["gold_v1_page_recall_10"]
            after = row[f"{same_label}_page_recall_10"]
            row["delta_recall_10_same_14"] = after - before if before is not None and after is not None else None
            individual_rows.append(row)
    _write_csv(output / "pilot_regrade.csv", summary_rows)
    _write_csv(output / "pilot_regrade_per_question.csv", individual_rows)
    _write_csv(output / "pilot_metric_denominators.csv", denominator_rows)


if __name__ == "__main__":
    main()
