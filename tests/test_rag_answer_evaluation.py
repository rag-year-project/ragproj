"""Offline checks for the judging CLI's inputs, denominators, and review boundary."""

import asyncio
import importlib.util
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from yearproj.evaluation.answer_evaluation import (
    AnswerReview,
    ClaimReview,
    grounded_answer_success,
)

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/evaluate_rag_answers.py"
SPEC = importlib.util.spec_from_file_location("pilot_rag_answer_judging", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
runner = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = runner
SPEC.loader.exec_module(runner)


def case(**overrides):
    row = {
        "q_id": "q1",
        "split": "development",
        "question": "Какая мощность?",
        "expected_outcome": "answerable",
        "response": {
            "status": "answered",
            "answer": "900 Вт.",
            "claims": [{"text": "900 Вт.", "citation_ids": ["rag-1:E1.1"]}],
        },
        "reference_answer": "900 Вт.",
        "contexts": ["Мощность 900 Вт."],
    }
    row.update(overrides)
    return row


class StaticScorer:
    async def ascore(self, **_: str):
        return SimpleNamespace(value=0.75)


class BrokenScorer:
    async def ascore(self, **_: str):
        raise TimeoutError("mock failure must not become a numeric score")


class EvaluatorTests(unittest.TestCase):
    def test_faithfulness_uses_claims_and_context_never_reference(self):
        row = case()
        row["response"]["answer"] += " Точную модель нужно уточнить."
        plan = runner.metric_plan(row)
        self.assertEqual(plan["faithfulness"]["response"], "900 Вт.")
        self.assertEqual(plan["faithfulness"]["retrieved_contexts"], row["contexts"])
        self.assertNotIn("reference", plan["faithfulness"])
        self.assertEqual(
            plan["context_precision"]["reference"], row["reference_answer"]
        )

    def test_partial_without_resolvable_reference(self):
        row = case(expected_outcome="partial")
        row["response"]["status"] = "partial"
        plan = runner.metric_plan(row)
        self.assertIsInstance(plan["faithfulness"], dict)
        self.assertEqual(plan["answer_relevancy"], "partial_or_non_answerable_scenario")
        self.assertEqual(plan["context_recall"], "missing_resolvable_reference")
        row["resolvable_reference"] = "Разрешимая часть."
        self.assertEqual(
            runner.metric_plan(row)["context_recall"]["reference"],
            row["resolvable_reference"],
        )

    def test_expected_clarification_is_not_an_answer_recall_target(self):
        row = case(
            expected_outcome="needs_clarification",
            response={"status": "needs_clarification", "claims": []},
        )
        self.assertEqual(
            runner.metric_plan(row),
            {
                "faithfulness": "no_factual_answer",
                "answer_relevancy": "no_factual_answer",
                "context_recall": "non_answerable_reference_scenario",
                "context_precision": "non_answerable_reference_scenario",
            },
        )

    def test_visual_reference_does_not_enter_text_context_metrics(self):
        row = case(
            visual_required=True,
            response={"status": "insufficient_evidence", "claims": []},
        )
        plan = runner.metric_plan(row)
        self.assertEqual(plan["context_recall"], "visual_reference_for_text_context")
        self.assertEqual(plan["context_precision"], "visual_reference_for_text_context")
        self.assertEqual(plan["faithfulness"], "no_factual_answer")

    def test_technical_error_does_not_become_model_refusal(self):
        row = case(response=None, technical_error="generation_failed")
        plan = runner.metric_plan(row)
        self.assertEqual(plan["faithfulness"], "technical_failure")
        self.assertIsInstance(plan["context_recall"], dict)
        self.assertEqual(runner.expert_row(row)["technical_error"], "generation_failed")

    def test_no_judge_gives_null_means_and_zero_denominators(self):
        results = asyncio.run(runner.judge_rows([case()], {}, set(runner.METRICS), 1))
        summary = runner.summaries(results)[0]
        for metric in runner.METRICS:
            with self.subTest(metric=metric):
                self.assertIsNone(summary["metrics"][metric]["mean"])
                self.assertEqual(summary["metrics"][metric]["n"], 0)
                self.assertEqual(
                    summary["metrics"][metric]["null_reasons"],
                    {
                        "judge_not_configured": 1,
                    },
                )

    def test_metric_exception_preserves_reason_and_other_scores(self):
        scorers = {"faithfulness": StaticScorer(), "context_recall": BrokenScorer()}
        row = asyncio.run(runner.judge_rows([case()], scorers, set(runner.METRICS), 1))[
            0
        ]
        self.assertEqual(row["metrics"]["faithfulness"]["value"], 0.75)
        self.assertIsNone(row["metrics"]["context_recall"]["value"])
        self.assertEqual(
            row["metrics"]["context_recall"]["reason"], "judge_error:TimeoutError"
        )
        self.assertEqual(
            row["metrics"]["answer_relevancy"]["reason"], "embedding_not_configured"
        )

    def test_named_human_review_is_required_and_keeps_missing_ratings_null(self):
        row = case()
        work = runner.expert_row(row)
        self.assertEqual(work["review_status"], "pending")
        self.assertTrue(work["review"]["claims"][0]["cited"])
        self.assertEqual(runner.human_scores([row], [work]), [])
        work.update(
            review_status="approved", reviewer="Эксперт", reviewed_at="2026-12-09"
        )
        work["review"]["claims"][0]["correctness"] = 2
        (human,) = runner.human_scores([row], [work])
        self.assertEqual(human["metrics"]["answer_correctness"], 1.0)
        self.assertIsNone(human["metrics"]["faithfulness"])
        self.assertEqual(
            runner.human_summaries([human])[0]["metrics"]["faithfulness"]["n"], 0
        )

    def test_rejects_duplicate_or_non_public_cases_and_remote_endpoints(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            runner.validate_cases([case(), case()])
        with self.assertRaisesRegex(ValueError, "only gold_v2"):
            runner.validate_cases([case(split="independent_test")])
        with self.assertRaisesRegex(ValueError, "local"):
            runner.loopback_url("https://api.openai.com/v1")
        with self.assertRaisesRegex(ValueError, "local"):
            runner.loopback_url("http://local-only@127.0.0.1:8080/v1")
        self.assertEqual(
            runner.loopback_url("http://127.0.0.1:8080/v1"), "http://127.0.0.1:8080/v1/"
        )

    def test_judge_must_match_successful_calibration_and_be_independent(self):
        identity = {
            "judge_model": "model-judge",
            "judge_revision": "rev-judge",
            "embedding_model": "model-embedding",
            "embedding_revision": "rev-emb",
            "strictness": 3,
            "timeout": 90,
            "judge_max_tokens": 1024,
        }
        proof = {
            **identity,
            "dataset": "synthetic_judge_calibration",
            "ragas_version": runner.RAGAS_VERSION,
            "passed": True,
        }
        with TemporaryDirectory() as temp:
            target = Path(temp) / "calibration.json"
            target.write_text(json.dumps(proof))
            args = SimpleNamespace(**identity, calibration=target)
            runner.verify_calibration(args, [case(model="generator")])
            with self.assertRaisesRegex(ValueError, "отличаться"):
                runner.verify_calibration(args, [case(model="model-judge")])
            args.strictness = 4
            with self.assertRaisesRegex(ValueError, "калибровкой"):
                runner.verify_calibration(args, [case(model="generator")])

    def test_strict_gasr_keeps_unreviewed_and_technical_failures_distinct(self):
        options = {"expected_status": "answered", "observed_status": "answered"}
        approved = ClaimReview(2, 2, True, (2,))
        self.assertEqual(
            grounded_answer_success(
                AnswerReview((approved,), (2, 2)), applicability=2, **options
            ),
            1,
        )
        self.assertEqual(
            grounded_answer_success(
                AnswerReview((approved,), (2, 1)), applicability=2, **options
            ),
            0,
        )
        self.assertIsNone(
            grounded_answer_success(
                AnswerReview((approved,), (2, None)), applicability=2, **options
            )
        )
        self.assertEqual(
            grounded_answer_success(
                None, expected_status=None, observed_status=None, technical_failure=True
            ),
            0,
        )
        self.assertEqual(
            grounded_answer_success(
                AnswerReview((), clarification_quality=2),
                expected_status="needs_clarification",
                observed_status="needs_clarification",
            ),
            1,
        )


class FinalizationEvaluationTests(unittest.TestCase):
    def test_identical_context_metrics_reuse_only_same_ordered_inputs(self):
        class CountingScorer:
            calls = 0

            async def ascore(self, **kwargs):
                self.calls += 1
                return SimpleNamespace(value=1.0)

        scorer = CountingScorer()
        rows = [
            case(q_id="1", contexts=["A", "B"]),
            case(q_id="2", contexts=["A", "B"]),
            case(q_id="3", contexts=["B", "A"]),
        ]
        output = asyncio.run(
            runner.judge_rows(
                rows,
                {"context_recall": scorer},
                {"context_recall"},
                1,
                reuse_context_scores=True,
            )
        )
        self.assertEqual(scorer.calls, 2)
        self.assertTrue(output[1]["metrics"]["context_recall"]["cache_hit"])
        self.assertNotIn("cache_hit", output[2]["metrics"]["context_recall"])

    def test_end_to_end_keeps_failures_and_pending_decisions(self):
        rows = [
            case(q_id="first", technical_error={"type": "truncated"}, response=None),
            case(q_id="second"),
        ]
        results = runner.end_to_end_rows(rows, [])
        self.assertEqual([row["value"] for row in results], [0, None])
        self.assertEqual(
            [row["reason"] for row in results],
            ["technical_failure", "expert_review_required"],
        )
