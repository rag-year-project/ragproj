"""Проверить повторяемость пилота и собрать таблицы из сырых JSON-отчётов.

Ранжирование и основной расчёт выполняет yearproj.evaluation.retrieval_evaluation.
Здесь формулы проверяются независимо по сохранённым физическим ключам.
"""

import argparse
import csv
import json
from collections import Counter
from fractions import Fraction
from math import isclose
from pathlib import Path
from statistics import median

MODELS = ("bm25", "tfidf")
METRICS = ("recall_at_1", "recall_at_5", "recall_at_10", "mrr_at_10")
QUESTION_METRICS = (*METRICS[:3], "reciprocal_rank_at_10")


def require(condition: bool, message: str) -> None:
    """Остановить сводку при рассогласовании даже с оптимизированным Python."""
    if not condition:
        raise ValueError(message)


def result_key(hit: dict) -> tuple[str, int]:
    """Получить канонический ключ физической страницы из JSON-выдачи."""
    return hit["doc_id"], hit["page_num"]


def verify_question(row: dict) -> list[Fraction] | None:
    """Пересчитать четыре метрики по журнальным позициям и эталону."""
    ranks = {result_key(hit): rank for rank, hit in enumerate(row["hits"], start=1)}
    require(len(ranks) == len(row["hits"]), "Повтор страницы в выдаче")
    require(all(hit["rank"] == rank for rank, hit in enumerate(row["hits"], start=1)),
            "Ранг не соответствует порядку выдачи")
    if row["annotation_status"] != "confirmed":
        require(row["metrics"] is None and row["relevant_pages"] is None,
                "У пропущенного вопроса обнаружены метрики или эталон")
        return None
    gold = {tuple(key) for key in row["relevant_pages"]}
    require(bool(gold), "Пустой эталон подтверждённого вопроса")
    found = [ranks[key] for key in gold if key in ranks and ranks[key] <= 10]
    exact = [Fraction(sum(rank <= depth for rank in found), len(gold))
             for depth in (1, 5, 10)]
    exact.append(Fraction(1, min(found)) if found else Fraction(0))
    for metric, expected in zip(QUESTION_METRICS, exact, strict=True):
        require(isclose(row["metrics"][metric], float(expected), abs_tol=1e-12),
                f"Метрика {metric} расходится для {row['q_id']}")
    return exact


def describe(questions: list[dict], expected: dict | None = None) -> dict:
    """Посчитать знаменатели, попадания и независимо проверить макросредние."""
    values = [value for row in questions if (value := verify_question(row)) is not None]
    count = len(values)
    averages = {
        key: float(sum(metric_values) / count)
        for key, metric_values in zip(METRICS, zip(*values, strict=True), strict=True)
    } if count else dict.fromkeys(METRICS)
    summary = {
        "evaluated_questions": count, "unjudged_questions": len(questions) - count,
        **averages,
        "no_hit_at_10": sum(value[2] == 0 for value in values),
        "any_hit_at_10": sum(value[2] > 0 for value in values),
        "all_gold_at_10": sum(value[2] == 1 for value in values),
    }
    if expected is not None:
        require(set(expected) == {*METRICS, "evaluated_questions", "unjudged_questions"},
                "Неполный набор полей макросводки")
        for key, value in expected.items():
            computed = summary[key]
            same = computed is None if value is None else (
                computed is not None and isclose(value, computed, abs_tol=1e-12)
            )
            require(same, f"Сводка {key} не совпадает с независимым расчётом")
    return summary


def unchanged_rows(rows: list[dict]) -> dict[str, dict]:
    """Изолировать детерминированное содержимое выдачи от времени запроса."""
    by_id = {row["q_id"]: {key: val for key, val in row.items() if key != "query_ns"}
             for row in rows}
    require(len(by_id) == len(rows), "Повтор вопроса в отчёте")
    return by_id


def write_csv(path: Path, rows: list[dict]) -> None:
    """Сохранить непустую таблицу CSV с устойчивым порядком полей."""
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(folder: Path) -> None:
    """Проверить три повторения и контроль основной выборки, записать сводки."""
    runs = [json.loads((folder / f"run-{i:02d}.json").read_bytes()) for i in range(1, 4)]
    control = json.loads((folder / "primary-check.json").read_bytes())
    reference = runs[0]
    primary_ids = set(reference["primary_q_ids"])
    require(reference["mode"] == "global" and reference["score_confirmed"]
            and reference["top_k"] == 10 and reference["confirmed_questions"] == 14
            and reference["benchmark_size"] == 15 and len(primary_ids) == 10,
            "Неверный протокол или состав пилота")
    for report in (*runs[1:], control):
        for key in ("mode", "top_k", "corpus_revision", "code_revision", "versions"):
            require(report[key] == reference[key], f"Различие в поле {key}")
    require(all(run["hashes"] == reference["hashes"] for run in runs), "Хеши повторов различаются")
    require(control["hashes"] == {key: reference["hashes"][key] for key in ("manifest", "pages")}
            | {"benchmark": reference["hashes"]["primary"]}, "Другие входы контрольного прогона")

    summaries: dict[str, dict] = {"primary": {}, "extended": {}}
    individual = []
    documents = []
    categories: Counter = Counter()
    performance = {}
    expected = {"primary": (10, 0), "extended": (14, 1)}
    per_model = {name: {row["q_id"]: row for row in reference["models"][name]["queries"]}
                 for name in MODELS}
    require(list(per_model["bm25"]) == list(per_model["tfidf"]), "Разный порядок вопросов у моделей")
    for name in MODELS:
        model = reference["models"][name]
        rows = model["queries"]
        data = unchanged_rows(rows)
        primary = [row for row in rows if row["q_id"] in primary_ids]
        require(unchanged_rows(primary) == unchanged_rows(control["models"][name]["queries"]),
                f"Основной и контрольный прогоны различаются для {name}")
        require(all(unchanged_rows(run["models"][name]["queries"]) == data
                    and run["models"][name]["summary"] == model["summary"]
                    and run["models"][name]["primary"]["summary"] == model["primary"]["summary"]
                    and run["models"][name]["parameters"] == model["parameters"] for run in runs),
                f"Повторы различаются для {name}")
        for dataset, selection, aggregate in (
            ("primary", primary, model["primary"]["summary"]),
            ("extended", rows, model["summary"]),
        ):
            result = describe(selection, aggregate)
            require((result["evaluated_questions"], result["unjudged_questions"]) == expected[dataset],
                    f"Неверный знаменатель для {dataset}")
            summaries[dataset][name] = result
            by_document: dict[str, list[dict]] = {}
            for row in selection:
                if row["relevant_pages"]:
                    doc_id = row["relevant_pages"][0][0]
                    by_document.setdefault(doc_id, []).append(row)
            for doc_id, questions in sorted(by_document.items()):
                documents.append({"dataset": dataset, "model": name,
                                  "doc_id": doc_id, **describe(questions)})
        times = [run["models"][name] for run in runs]
        performance[name] = {
            key: {"values_ms": vals, "min_ms": min(vals), "median_ms": median(vals), "max_ms": max(vals)}
            for key, vals in (
                ("build", [run["index_build_ns"] / 1e6 for run in times]),
                ("primary_query_medians", [run["primary"]["median_query_ns"] / 1e6 for run in times]),
                ("extended_query_medians", [run["median_query_ns"] / 1e6 for run in times]),
            )
        }

    for q_id, first in per_model["bm25"].items():
        second = per_model["tfidf"][q_id]
        require(all(first[key] == second[key] for key in ("annotation_status", "question", "relevant_pages")),
                f"Разные исходные данные у вопроса {q_id}")
        if first["relevant_pages"] is None:
            require(q_id == "14", "Непредусмотренный пропуск")
            continue
        gold = [tuple(key) for key in first["relevant_pages"]]
        model_hits = [row["metrics"]["recall_at_10"] > 0 for row in (first, second)]
        category = {(True, True): "both", (True, False): "bm25_only",
                    (False, True): "tfidf_only", (False, False): "neither"}[tuple(model_hits)]
        categories[category] += 1
        for name in MODELS:
            row = per_model[name][q_id]
            hits = {result_key(hit): hit for hit in row["hits"]}
            individual.append({
                "q_id": q_id, "question": row["question"], "doc_id": gold[0][0],
                "scope": "primary" if q_id in primary_ids else "extra", "model": name,
                "target_pages": json.dumps([key[1] for key in gold]),
                "gold_ranks_at_10": json.dumps({key[1]: hits[key]["rank"] if key in hits else None for key in gold}),
                "missing_gold_at_10": json.dumps([key[1] for key in gold if key not in hits]),
                "nonpositive_gold_hits": json.dumps({key[1]: hits[key]["score"]
                                                     for key in gold if key in hits and hits[key]["score"] <= 0}),
                **row["metrics"], "category": category,
            })

    summary = {
        "data": {key: reference[key] for key in ("corpus_revision", "code_revision", "hashes", "versions",
                                                  "documents", "pages", "top_k", "primary_q_ids")},
        "parameters": {name: reference["models"][name]["parameters"] for name in MODELS},
        "indexed_pages": {name: reference["models"][name]["indexed_pages"] for name in MODELS},
        "summaries": summaries, "performance": performance,
        "categories": {key: categories[key] for key in ("both", "bm25_only", "tfidf_only", "neither")},
        "checks": {"exact_ranking_and_metrics_repeated": True, "primary_matches_separate_run": True},
    }
    (folder / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_csv(folder / "questions.csv", individual)
    write_csv(folder / "documents.csv", documents)


def main() -> None:
    """Принять путь к каталогу сохранённых экспериментальных запусков."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    summarize(parser.parse_args().folder)


if __name__ == "__main__":
    main()
