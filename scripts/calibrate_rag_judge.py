"""Контролируемая калибровка независимого judge RAGAS без вопросов банка."""

import argparse
import asyncio
import json
from contextlib import AsyncExitStack
from pathlib import Path

from evaluate_rag_answers import (
    METRICS,
    RAGAS_VERSION,
    judge_rows,
    loopback_url,
    make_scorers,
)

QUESTION = "Какова мощность прибора и сколько длится стандартный цикл?"
FACTS = ["Номинальная мощность 900 Вт.", "Стандартный цикл длится 40 минут."]
REFERENCE = "Мощность 900 Вт. Стандартный цикл длится 40 минут."


def calibration_cases() -> list[dict]:
    """Задать две подтверждённые величины и контроли полноты, релевантности и статуса."""
    rows = []
    for key, contexts, claims, status, expected in (
        ("supported", FACTS, FACTS, "answered", "answerable"),
        (
            "unsupported",
            FACTS,
            ["Есть беспроводное подключение."],
            "answered",
            "answerable",
        ),
        (
            "wrong_value",
            FACTS,
            ["Номинальная мощность 1200 Вт."],
            "answered",
            "answerable",
        ),
        (
            "irrelevant",
            FACTS + ["Корпус прибора серый."],
            ["Корпус прибора серый."],
            "answered",
            "answerable",
        ),
        ("incomplete", FACTS[:1], FACTS[:1], "partial", "answerable"),
        ("clarification", FACTS, [], "needs_clarification", "needs_clarification"),
        (
            "abstention",
            ["Индекс разделов руководства."],
            [],
            "insufficient_evidence",
            "insufficient_evidence",
        ),
    ):
        rows.append(
            {
                "q_id": key,
                "split": "development",
                "configuration": "synthetic_calibration",
                "question": QUESTION,
                "contexts": contexts,
                "expected_outcome": expected,
                "reference_answer": REFERENCE if expected == "answerable" else None,
                "response": {
                    "status": status,
                    "claims": [{"text": fact} for fact in claims],
                    "answer": " ".join(claims),
                },
            }
        )
    return rows


def decisions(measured: list[dict]) -> dict[str, bool]:
    """Проверить зафиксированные до запуска направления и минимальные пороги."""
    metrics = {row["q_id"]: row["metrics"] for row in measured}

    def at_least(case, metric, threshold):
        value = metrics[case][metric]["value"]
        return value is not None and value >= threshold

    def at_most(case, metric, threshold):
        value = metrics[case][metric]["value"]
        return value is not None and value <= threshold

    relevant = metrics["supported"]["answer_relevancy"]["value"]
    irrelevant = metrics["irrelevant"]["answer_relevancy"]["value"]
    return {
        "supported_faithfulness": at_least("supported", "faithfulness", 0.8),
        "unsupported_faithfulness": at_most("unsupported", "faithfulness", 0.5),
        "wrong_number_faithfulness": at_most("wrong_value", "faithfulness", 0.5),
        "irrelevant_response_relevancy": (
            relevant is not None
            and irrelevant is not None
            and relevant - irrelevant >= 0.05
        ),
        "supported_context_precision": at_least("supported", "context_precision", 0.8),
        "incomplete_context_recall": (
            at_least("supported", "context_recall", 0.8)
            and at_most("incomplete", "context_recall", 0.7)
        ),
        "clarification_and_abstention_applicability": all(
            all(
                metric["value"] is None and metric["reason"]
                for metric in metrics[case].values()
            )
            for case in ("clarification", "abstention")
        ),
    }


async def run(args):
    setup_error = None
    async with AsyncExitStack() as stack:
        try:
            scorers = await make_scorers(stack, args)
        except Exception as exc:  # noqa: BLE001 - record external judge setup errors
            setup_error = f"judge_setup_error:{type(exc).__name__}"
            scorers = {}
        measured = await judge_rows(
            calibration_cases(), scorers, set(METRICS), args.timeout, setup_error
        )
    checks = decisions(measured)
    report = {
        "dataset": "synthetic_judge_calibration",
        "ragas_version": RAGAS_VERSION,
        "judge_model": args.judge_model,
        "judge_revision": args.judge_revision,
        "embedding_model": args.embedding_model,
        "embedding_revision": args.embedding_revision,
        "timeout": args.timeout,
        "judge_max_tokens": args.judge_max_tokens,
        "strictness": args.strictness,
        "setup_error": setup_error,
        "checks": checks,
        "passed": all(checks.values()),
        "cases": measured,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return 0 if report["passed"] else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in (
        "judge-url",
        "judge-model",
        "judge-revision",
        "embedding-url",
        "embedding-model",
        "embedding-revision",
    ):
        parser.add_argument(f"--{option}", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=90)
    parser.add_argument("--judge-max-tokens", type=int, default=1024)
    parser.add_argument("--strictness", type=int, default=3)
    args = parser.parse_args()
    for endpoint in (args.judge_url, args.embedding_url):
        try:
            loopback_url(endpoint)
        except ValueError as exc:
            parser.error(str(exc))
    if min(args.timeout, args.judge_max_tokens, args.strictness) <= 0:
        parser.error(
            "Ограничения времени, токенов и strictness должны быть положительными"
        )
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
