"""Numerical, contract, and integration tests for the CP5 evaluator."""

import csv
import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from yearproj.cp5.metrics import box_iou, score
from yearproj.cp5.reporting import report
from yearproj.cp5.statistics import compare

BOX = [0.1, 0.1, 0.4, 0.4]
OTHER = [0.5, 0.5, 0.9, 0.9]
JUDGE = {
    "model": "judge",
    "revision": "v1",
    "prompt_sha256": "a" * 64,
    "config_sha256": "b" * 64,
}


def entry(page, doc="MAN-1", *, bbox=None, kind="text"):
    return {"doc_id": doc, "page_num": page, "bbox": bbox, "type": kind}


def hit(page, doc="MAN-1", *, regions=None):
    value = {"doc_id": doc, "page_num": page}
    if regions is not None:
        value["regions"] = regions
    return value


def question(options, *, identifier="a", doc="MAN-1", **overrides):
    return {
        "id": identifier,
        "doc_id": doc,
        "task": "mixed",
        "difficulty": "medium",
        "modality": "mixed",
        "status": "candidate",
        "required_facts": ["900 W", "high setting"],
        "evidence_sets": options,
        **overrides,
    }


class RetrievalTests(unittest.TestCase):
    def test_partial_union_does_not_make_sufficient_set(self):
        row = question([[entry(2), entry(3)], [entry(4), entry(5)]])
        pred = {"id": "a", "hits": [hit(99), hit(2), hit(2), hit(4)]}
        result = score(row, pred, 5)
        self.assertEqual(result["recall"], 0.5)
        self.assertEqual(result["precision"], 2 / 5)
        self.assertEqual(result["mrr"], 0.5)
        self.assertEqual(result["document_recall"], 1.0)
        self.assertEqual(result["cer"], 0.0)
        self.assertAlmostEqual(
            result["ndcg"],
            (1 / math.log2(3) + 1 / math.log2(4))
            / sum(1 / math.log2(rank + 1) for rank in range(1, 5)),
        )
        pred["hits"].append(hit(5))
        self.assertEqual(score(row, pred, 5)["cer"], 1.0)

    def test_page_and_document_ranks_use_separate_keys_and_cutoffs(self):
        row = question([[entry(1), entry(7, "MAN-2")]])
        pred = {"id": "a", "hits": [hit(7), hit(1), hit(7, "MAN-2")]}
        self.assertEqual(score(row, pred, 1)["recall"], 0.0)
        self.assertEqual(score(row, pred, 2)["document_recall"], 1.0)
        pred["document_hits"] = ["MAN-3", "MAN-3", "MAN-2", "MAN-1"]
        self.assertEqual(score(row, pred, 1)["document_recall"], 0.0)
        self.assertEqual(score(row, pred, 2)["document_recall"], 0.5)
        self.assertEqual(score(row, pred, 3)["cer"], 1.0)

    def test_no_gold_differs_from_empty_hits(self):
        pred = {"id": "a", "hits": []}
        self.assertIsNone(score(question([]), pred, 1)["recall"])
        self.assertEqual(score(question([[entry(1)]]), pred, 1)["recall"], 0.0)
        with self.assertRaises(ValueError):
            score(question([[]]), pred, 1)

    def test_malformed_predictions_are_rejected_even_beyond_cutoff(self):
        row = question([[entry(1)]])
        for last in [
            hit(True),
            hit(0),
            hit(2, " MAN-1"),
            hit(2, regions=[[0, 0, 2, 1]]),
        ]:
            with self.subTest(last=last), self.assertRaises(ValueError):
                score(row, {"id": "a", "hits": [hit(1), last]}, 1)
        with self.assertRaises(ValueError):
            score(row, {"id": "a", "hits": []}, 0)


class GroundingTests(unittest.TestCase):
    def test_geometry_and_numerical_boundaries(self):
        self.assertAlmostEqual(box_iou([0, 0, 0.5, 1], [0.25, 0, 0.75, 1]), 1 / 3)
        self.assertEqual(box_iou([0, 0, 0.5, 1], [0.5, 0, 1, 1]), 0.0)
        self.assertEqual(box_iou([0, 0, 1e-200, 1e-200], [0, 0, 1e-200, 1e-200]), 1.0)
        for box in [
            [0, 0, 0, 1],
            [0.9, 0, 0.2, 1],
            [False, 0, 1, 1],
            [0, 0, 1, math.nan],
        ]:
            with self.subTest(box=box), self.assertRaises(ValueError):
                box_iou(box, BOX)

    def test_text_page_is_required_without_a_visual_region(self):
        row = question([[entry(1, bbox=BOX, kind="table"), entry(2, bbox=OTHER)]])
        pred = {"id": "a", "hits": [hit(1, regions=[BOX]), hit(98, regions=[BOX])]}
        partial = score(row, pred, 5)
        self.assertEqual(partial["region_hit"], 1.0)
        self.assertEqual(partial["visual_evidence_recall"], 1.0)
        self.assertEqual(partial["grounding_page_precision"], 0.5)
        self.assertEqual(partial["grounded_cer"], 0.0)
        pred["hits"].append(hit(2))
        self.assertEqual(score(row, pred, 5)["grounded_cer"], 1.0)

    def test_grounded_cer_cannot_mix_alternatives(self):
        row = question(
            [
                [entry(1, bbox=BOX, kind="table"), entry(2)],
                [entry(3, bbox=OTHER, kind="diagram"), entry(4)],
            ]
        )
        pred = {"id": "a", "hits": [hit(1, regions=[BOX]), hit(3, regions=[]), hit(4)]}
        result = score(row, pred, 5)
        self.assertEqual(result["cer"], 1.0)
        self.assertEqual(result["visual_evidence_recall"], 1.0)
        self.assertEqual(result["grounded_cer"], 0.0)
        pred["hits"][1]["regions"] = [OTHER]
        self.assertEqual(score(row, pred, 5)["grounded_cer"], 1.0)

    def test_distinct_components_need_distinct_predicted_boxes(self):
        row = question(
            [
                [
                    entry(1, bbox=[0, 0, 0.5, 1], kind="panel"),
                    entry(1, bbox=[0.5, 0, 1, 1], kind="panel"),
                ]
            ]
        )
        pred = {"id": "a", "hits": [hit(1, regions=[[0, 0, 1, 1]] * 2)]}
        result = score(row, pred, 1)
        self.assertEqual(result["mean_iou"], 0.5)
        self.assertEqual(result["visual_evidence_recall"], 0.5)
        self.assertEqual(result["grounded_cer"], 0.0)
        pred["hits"][0]["regions"].append([0, 0, 0.5, 1])
        self.assertEqual(score(row, pred, 1)["grounded_cer"], 1.0)

    def test_no_grounding_support_and_measured_failure_differ(self):
        row = question([[entry(1, bbox=BOX, kind="diagram")]])
        pred = {"id": "a", "hits": [hit(1)]}
        self.assertIsNone(score(row, pred, 1)["region_hit"])
        pred["grounding_evaluated"] = True
        self.assertEqual(score(row, pred, 1)["region_hit"], 0.0)
        self.assertIsNone(score(row, pred, 1)["grounding_page_precision"])
        self.assertIsNone(
            score(question([[entry(1, kind="diagram")]]), pred, 1)["region_hit"]
        )
        pred["hits"][0]["regions"] = [BOX]
        row["visual_required"] = False
        self.assertIsNone(score(row, pred, 1)["region_hit"])


class GenerationTests(unittest.TestCase):
    def test_multicomponent_answers_and_all_assessment_axes(self):
        row = question([[entry(1)]], task="clarification")
        pred = {
            "id": "a",
            "hits": [],
            "answer": "example",
            "assessment": {
                "source": "human",
                "claims": [
                    {
                        "correctness": 2,
                        "faithfulness": 2,
                        "cited": True,
                        "citation_correctness": [2],
                    },
                    {"correctness": 2, "faithfulness": 0, "cited": False},
                    {
                        "correctness": 0,
                        "faithfulness": 1,
                        "cited": True,
                        "citation_correctness": [0],
                    },
                ],
                "component_ratings": [2, 0],
                "clarification_quality": 1,
                "abstention_quality": 2,
            },
        }
        result = score(row, pred, 5)
        self.assertAlmostEqual(result["answer_correctness"], 2 / 3)
        self.assertEqual(result["answer_completeness"], 0.5)
        self.assertEqual(result["faithfulness"], 0.5)
        self.assertEqual(result["citation_correctness"], 0.5)
        self.assertAlmostEqual(result["citation_coverage"], 2 / 3)
        self.assertAlmostEqual(result["unsupported_claim_rate"], 2 / 3)
        self.assertEqual(result["clarification_quality"], 0.5)
        self.assertIsNone(result["abstention_quality"])
        pred["assessment"]["component_ratings"] = [2, None]
        self.assertIsNone(score(row, pred, 5)["answer_completeness"])
        pred["assessment"]["component_ratings"] = [2]
        with self.assertRaises(ValueError):
            score(row, pred, 5)

    def test_invalid_ratings_and_timings(self):
        row = question([], task="insufficient_evidence")
        pred = {
            "id": "a",
            "hits": [],
            "assessment": {"source": "llm", "abstention_quality": 2},
            "peak_rss_bytes": 1000,
            "total_ms": 8,
        }
        self.assertEqual(score(row, pred, 1)["abstention_quality"], 1.0)
        for key, value in [
            ("total_ms", -1),
            ("retrieval_ms", math.inf),
            ("peak_rss_bytes", 0.2),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                score(row, {**pred, key: value}, 1)
        pred["assessment"]["abstention_quality"] = True
        with self.assertRaises(ValueError):
            score(row, pred, 1)


class SummaryTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            question([[entry(1)]], identifier="a"),
            question([[entry(2)]], identifier="b"),
            question([[entry(3, "MAN-2")]], identifier="c", doc="MAN-2"),
            question([], identifier="d", doc="MAN-3"),
        ]
        self.left = [
            {"id": "a", "hits": [], "retrieval_ms": 10},
            {"id": "b", "hits": [], "retrieval_ms": 20},
            {"id": "c", "hits": [hit(3, "MAN-2")]},
            {"id": "d", "hits": [], "retrieval_ms": 90},
        ]
        self.right = [
            {"id": "a", "hits": [hit(1)]},
            {"id": "b", "hits": [hit(2)]},
            {"id": "c", "hits": [hit(3, "MAN-2")]},
            {"id": "d", "hits": []},
        ]

    def test_report_outputs_denominators_latency_groups_and_errors(self):
        self.left[0]["assessment"] = {"source": "human", "component_ratings": [0, 2]}
        self.left[1]["assessment"] = {"source": "llm", "component_ratings": [2, 2]}
        with TemporaryDirectory() as temp:
            output = Path(temp)
            summary = report(self.rows, self.left, output)
            content = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary, content)
            recall = summary["by"]["modality"]["mixed"]["metrics"]["recall@10"]
            self.assertEqual((recall["n"], recall["sum"], recall["missing"]), (3, 1, 1))
            retrieval = summary["overall"]["metrics"]["retrieval_ms"]
            self.assertEqual((retrieval["p50"], retrieval["p95"]), (20, 90))
            self.assertEqual(summary["error_counts"]["page_miss@10"], 2)
            self.assertEqual(
                set(summary["overall"]["generation_by_source"]), {"human", "llm"}
            )
            self.assertIn(
                "recall@10", (output / "metrics.svg").read_text(encoding="utf-8")
            )
            with (output / "per_question.csv").open(
                newline="", encoding="utf-8"
            ) as file:
                data = list(csv.DictReader(file))
            self.assertEqual([row["id"] for row in data], ["a", "b", "c", "d"])
            self.assertEqual(data[-1]["recall@10"], "")

    def test_paired_question_weight_and_pdf_cluster_intervals(self):
        result = compare(self.rows, self.left, self.right, n_boot=100)
        self.assertEqual(result, compare(self.rows, self.left, self.right, n_boot=100))
        metrics = result["overall"]["metrics"]
        self.assertEqual(metrics["recall@1"]["n_pairs"], 3)
        self.assertEqual(metrics["recall@1"]["n_clusters"], 2)
        self.assertEqual(metrics["recall@1"]["a_sum"], 1.0)
        self.assertEqual(metrics["recall@1"]["b_sum"], 3.0)
        self.assertEqual(metrics["recall@1"]["delta"], 2 / 3)
        self.assertEqual(metrics["recall@1"]["ci_low"], 0.0)
        self.assertEqual(metrics["recall@1"]["ci_high"], 1.0)
        self.assertEqual(metrics["retrieval_ms"]["n_pairs"], 0)

    def test_cross_pdf_evidence_joins_clusters_and_no_ci_for_one_cluster(self):
        self.rows[1]["evidence_sets"][0].append(entry(3, "MAN-2"))
        result = compare(self.rows, self.left, self.right, n_boot=10)
        metric = result["overall"]["metrics"]["recall@1"]
        self.assertEqual(metric["n_clusters"], 1)
        self.assertIsNone(metric["ci_low"])

    def test_comparison_requires_aligned_unique_ids(self):
        with self.assertRaises(ValueError):
            compare(self.rows, self.left, self.right[1:] + self.right[:1])
        with self.assertRaises(ValueError):
            compare(self.rows[:-1] + self.rows[:1], self.left, self.right)

    def test_generation_is_only_paired_with_matching_assessment_source(self):
        self.left[0]["assessment"] = {"source": "human", "component_ratings": [0, 0]}
        self.right[0]["assessment"] = {"source": "llm", "component_ratings": [2, 2]}
        self.left[1]["assessment"] = {"source": "human", "component_ratings": [0, 0]}
        self.right[1]["assessment"] = {"source": "human", "component_ratings": [2, 2]}
        result = compare(self.rows, self.left, self.right, n_boot=10)
        metric = result["overall"]["generation_by_source"]["human"][
            "answer_completeness"
        ]
        self.assertEqual(metric["n_pairs"], 1)
        self.assertEqual(metric["delta"], 1.0)
        self.assertIsNone(metric["ci_low"])

    def test_judge_configuration_is_reported_and_cannot_be_mixed(self):
        self.left[0]["assessment"] = {"source": "llm", **JUDGE}
        self.left[1]["assessment"] = {"source": "llm", **JUDGE}
        with TemporaryDirectory() as temp:
            output = Path(temp)
            summary = report(self.rows, self.left, output)
            self.assertEqual(
                summary["overall"]["generation_by_source"]["llm"]["judge"], JUDGE
            )
            self.left[1]["assessment"]["revision"] = "v2"
            with self.assertRaisesRegex(ValueError, "different judges"):
                report(self.rows, self.left, output)
            del self.left[1]["assessment"]["revision"]
            with self.assertRaisesRegex(ValueError, "all four fields"):
                report(self.rows, self.left, output)

    def test_paired_llm_comparison_checks_configuration(self):
        self.left[0]["assessment"] = {"source": "llm", **JUDGE}
        self.right[0]["assessment"] = {"source": "llm", **JUDGE}
        summary = compare(self.rows, self.left, self.right, n_boot=10)
        self.assertEqual(summary["llm_judge"], JUDGE)
        self.right[0]["assessment"]["prompt_sha256"] = "c" * 64
        with self.assertRaisesRegex(ValueError, "identical judge provenance"):
            compare(self.rows, self.left, self.right, n_boot=10)

    def test_partial_document_match_is_an_incomplete_set(self):
        self.rows[0]["evidence_sets"][0].append(entry(3, "MAN-2"))
        with TemporaryDirectory() as temp:
            summary = report(self.rows, self.right, Path(temp))
        self.assertEqual(summary["error_counts"]["incomplete_documents@10"], 1)


if __name__ == "__main__":
    unittest.main()
