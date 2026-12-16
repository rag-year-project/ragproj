"""Пересчитать CP4 по сохранённому JSON без индекса и обращений к LLM."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from statistics import mean, median

from yearproj.retrieval.retrieval_contract import RankedHit

HERE = Path(__file__).resolve().parent
# Только офлайн-оценка. Импорт yearproj уже завершён из runtime.
sys.path.insert(0, str(HERE.parents[1] / "src/yearproj"))
from evaluation import evaluation_pipeline as ev
from evaluation.answer_evaluation import (
    AnswerReview,
    ClaimReview,
    grounded_answer_success,
)

sys.path.pop(0)

COMPONENTS = {"Q01": 3, "Q02": 1, "Q05": 2, "Q06": 2, "Q07": 1, "Q08": 2}


def digest(path):
    return hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()


def retrieval(q, ranking):
    doc = q["doc"]
    groups = q["groups"]
    if not groups:
        return {}
    # Каждая группа здесь содержит альтернативы по одной странице одного MAN.
    keys = [tuple((doc, p) for p in group) for group in groups]
    gold = ev.GoldQuestion(
        q["id"],
        judgments=tuple(
            ev.PageJudgment(key, 2, "confirmed") for group in keys for key in group
        ),
        groups=tuple(
            ev.EvidenceGroup(str(i), tuple(frozenset([key]) for key in group), True)
            for i, group in enumerate(keys)
        ),
        interchangeable_pages=tuple(group for group in keys if len(group) > 1),
    )
    # score использует только порядок. Не восстанавливаем веса BM25.
    run = ev.RankedRun(
        q["id"],
        tuple(RankedHit(d, p, 0.0) for d, p in ranking["pages"]),
        tuple(ranking["manuals"]),
        frozenset(ranking["scope"]),
    )
    result = ev.score(run, gold)
    return {
        k: v
        for k, v in result.items()
        if k in {"doc_available", "complete_evidence_10", "page_rr_10", "doc_rr_10"}
        or k
        in {
            f"{level}_{metric}_{cut}"
            for level in ("page", "doc")
            for metric in ("hit", "recall")
            for cut in (1, 5, 10)
        }
    }


def expert(q, row, review):
    response = row.get("response", {})
    expected = q["expected"]
    actual = response.get("status")
    ratings = None
    metrics = {}
    if review is not None:
        if "error" in row:
            raise ValueError("Для технического сбоя оценка не требуется")
        if len(review.get("components", [])) != COMPONENTS.get(q["id"], 0):
            raise ValueError(f"Проверьте число компонентов {q['id']}")
        for value in [
            *review.get("components", []),
            review.get("applicability"),
            review.get("clarification"),
            review.get("abstention"),
            *(
                v
                for c in review["claims"]
                for v in (
                    c["correctness"],
                    c["faithfulness"],
                    *c["citation_correctness"],
                )
            ),
        ]:
            if value is not None and (type(value) is not int or value not in (0, 1, 2)):
                raise ValueError("Нужны оценки 0, 1, 2 или null")
        claims = []
        for c, r in zip(row["claims"], review["claims"], strict=True):
            if len(c["citations"]) != len(r["citation_correctness"]):
                raise ValueError("Разное число ссылок и оценок")
            claims.append(
                ClaimReview(
                    r["correctness"],
                    r["faithfulness"],
                    bool(c["citations"]),
                    tuple(r["citation_correctness"]),
                )
            )
        ratings = AnswerReview(
            tuple(claims),
            review.get("components"),
            review.get("clarification"),
            review.get("abstention"),
        )
        for field in ("correctness", "faithfulness"):
            metrics[field] = [
                int(getattr(c, field) == 2)
                for c in claims
                if getattr(c, field) is not None
            ]
        metrics["citation_support"] = [
            int(v == 2) for c in claims for v in c.citation_correctness if v is not None
        ]
        metrics["unsupported_claims"] = [
            int(c.faithfulness == 0) for c in claims if c.faithfulness is not None
        ]
    success = grounded_answer_success(
        ratings,
        expected_status=expected,
        observed_status=actual,
        applicability=(review or {}).get("applicability"),
        technical_failure="error" in row,
    )
    if success is not None:
        metrics["grounded_success"] = [success]
        metrics["success_" + expected] = [success]
    return metrics


def review_form(path, target):
    """Пустые поля для рецензента, в порядке утверждений и цитат из журнала."""
    data = json.loads(path.read_bytes())
    if data["config"]["mode"] == "search" or any(
        r.get("pending") for r in data["rows"]
    ):
        raise ValueError("Нужны завершённые ответы сервиса")
    questions = {
        q["id"]: q
        for q in json.loads((HERE / "questions.json").read_bytes())["questions"]
    }
    reviews = {}
    for r in data["rows"]:
        if "error" in r:
            continue
        key = r["id"]
        item = {
            "claims": [
                {
                    "correctness": None,
                    "faithfulness": None,
                    "citation_correctness": [None] * len(c["citations"]),
                }
                for c in r["claims"]
            ],
            "note": "",
        }
        if key in COMPONENTS:
            item.update(components=[None] * COMPONENTS[key], applicability=None)
        elif questions[key]["expected"] == "needs_clarification":
            item["clarification"] = None
        else:
            item["abstention"] = None
        reviews[key] = item
    with target.open("x", encoding="utf-8") as out:
        json.dump(
            {"run_sha256": digest(path), "reviewer": "", "reviews": reviews},
            out,
            ensure_ascii=False,
            indent=2,
        )
        out.write("\n")


def summary(path, review_path=None):
    data = json.loads(path.read_bytes())
    cfg = data["config"]
    source = HERE / "questions.json"
    if digest(source) != cfg["questions_sha256"]:
        raise ValueError("Изменилась версия вопросов")
    questions = json.loads(source.read_bytes())["questions"]
    if cfg["mode"] == "pilot":
        questions = questions[:1]
    reviews = {}
    if review_path:
        reviewed = json.loads(review_path.read_bytes())
        if reviewed["run_sha256"] != digest(path):
            raise ValueError("Рецензия для другого запуска")
        reviews = reviewed["reviews"]
    rows = data["rows"]
    if [r["id"] for r in rows] != [q["id"] for q in questions[: len(rows)]]:
        raise ValueError("Нарушена последовательность")
    done = [r for r in rows if not r.get("pending")]
    ok = [r for r in done if "error" not in r]
    if not reviews.keys() <= {r["id"] for r in ok}:
        raise ValueError("Лишняя оценка")
    times = [r["seconds"] for r in ok]
    warm = [r["seconds"] for r in ok if not r["first"]]
    result = {
        "mode": cfg["mode"],
        "planned": len(questions),
        "completed": len(done),
        "returned": len(ok),
        "review_entries": len(reviews),
        "rank_eligible_planned": sum(bool(q["groups"]) for q in questions),
        "build_s": [s.get("build_including_prepare_s") for s in data["sessions"]],
        "prepare_s": [s.get("prepare_s") for s in data["sessions"]],
        "timeouts": sum(r["error"]["timeout"] for r in done if "error" in r),
        "errors_including_timeouts": len(done) - len(ok),
        "initialization_errors": sum("error" in s for s in data["sessions"]),
        "first_s": [r.get("seconds") for r in done if r["first"]],
        "median_success_s": median(times) if times else None,
        "max_success_s": max(times, default=None),
        "warm_n": len(warm),
        "median_warm_s": median(warm) if warm else None,
        "max_warm_s": max(warm, default=None),
    }
    values = {}
    for phase in ("retrieval", "context", "generation", "validation"):
        sample = [r["timings_ms"][phase] for r in ok if "timings_ms" in r]
        if sample:
            result[phase + "_ms"] = {
                "n": len(sample),
                "median": median(sample),
                "max": max(sample),
            }
    for q, r in zip(questions, rows, strict=False):
        if r.get("pending"):
            continue
        if "ranking" in r:
            for name, v in retrieval(q, r["ranking"]).items():
                values.setdefault(name, []).append(v)
        if cfg["mode"] == "search":
            continue
        response = r.get("response", {})
        sources = response.get("sources", [])
        values.setdefault("status", []).append(response.get("status") == q["expected"])
        if q["doc"]:
            same = [s["page"] for s in sources if s["doc_id"] == q["doc"]]
            values.setdefault("source_doc", []).append(bool(same))
            covered = [bool(set(g).intersection(same)) for g in q["groups"]]
            values.setdefault("source_page", []).append(any(covered))
            values.setdefault("source_all_groups", []).append(all(covered))
        for name, items in expert(q, r, reviews.get(q["id"])).items():
            values.setdefault(name, []).extend(items)
    # Не публиковать смещённую долю только по автоматически известным провалам.
    if cfg["mode"] != "search":
        result["grounded_decided"] = len(values.get("grounded_success", []))
    for name in list(values):
        if name == "grounded_success" or name.startswith("success_"):
            n = sum(
                name in ("grounded_success", "success_" + q["expected"])
                for q, r in zip(questions, rows, strict=False)
                if not r.get("pending")
            )
            if len(values[name]) != n:
                del values[name]
    for name, items in values.items():
        result[name] = {
            "sum": sum(items),
            "n": len(items),
            "mean": mean(items) if items else None,
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    review = parser.add_mutually_exclusive_group()
    review.add_argument("--review", type=Path)
    review.add_argument("--init-review", type=Path)
    args = parser.parse_args()
    print(json.dumps(summary(args.run, args.review), indent=2, ensure_ascii=False))
    if args.init_review:
        review_form(args.run, args.init_review)
