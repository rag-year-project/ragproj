"""Контракт предварительной достаточности и подтверждённого переноса Gold v2."""

import json
import tempfile
import unittest
from pathlib import Path

from yearproj.evaluation.evaluation_pipeline import RankedRun, score
from yearproj.evaluation.pilot_evaluation import (
    adapt_answer_review,
    adapt_bank_row,
    build_gold_v2_overlay,
    load_gold_v2_overlay,
    score_human_answer,
)
from yearproj.retrieval.retrieval_contract import RankedHit

META = Path(__file__).resolve().parents[1] / "data" / "meta"
OVERLAY = META / "benchmark_pilot_v1_review" / "gold_v2_overlay.json"
APPROVED = META / "lexical_gold_v2" / "approved_2026-12-08"
BANK = META / "benchmark_pilot_v1" / "development_validation.jsonl"


def row(*, evidence_status="draft_sufficient_sets", outcome="answerable", review="pending"):
    return {
        "id": "PB-N01",
        "modality": "Text",
        "outcome": outcome,
        "evidence_status": evidence_status,
        "human_review": {"status": review},
        "evidence_sets": [
            [{"doc_id": "MAN-1", "page_num": 1}, {"doc_id": "MAN-1", "page_num": 2}],
            [{"doc_id": "MAN-1", "page_num": 3}],
        ],
    }


def run(qid, doc, *pages):
    return RankedRun(qid, tuple(RankedHit(doc, n, 1.0) for n in pages))


class PilotEvaluationTest(unittest.TestCase):
    def test_pending_requires_opt_in_for_preliminary_coverage(self):
        reference = adapt_bank_row(row())
        metrics = score(run("PB-N01", "MAN-1", 1, 2), reference.gold)
        self.assertIsNone(metrics["complete_evidence_10"])
        self.assertEqual(reference.null_reasons["complete_evidence_10"], "pending_expert_review")
        experimental = adapt_bank_row(row(), allow_preliminary=True)
        self.assertEqual(experimental.evidence_scope, "draft_sufficient_sets")
        self.assertNotIn("complete_evidence_10", experimental.null_reasons)
        for pages, expected in [((1,), False), ((1, 2), True), ((3,), True)]:
            with self.subTest(pages=pages):
                measures = score(run("PB-N01", "MAN-1", *pages), experimental.gold)
                self.assertIs(measures["complete_evidence_10"], expected)
                self.assertIsNone(measures["page_recall_10"])
        self.assertEqual(experimental.null_reasons["page_recall_10"], "no_positive_page_judgments")

    def test_partial_support_and_unknown_do_not_earn_complete_coverage(self):
        scenarios = (
            ("historical_relevance", "answerable", "historical_relevance"),
            ("draft_sufficient_sets", "partial", "partial_requires_components"),
            ("support_only", "clarify", "support_only"),
            ("not_applicable", "insufficient_evidence", "not_applicable"),
        )
        for status, outcome, reason in scenarios:
            with self.subTest(status=status, outcome=outcome):
                reference = adapt_bank_row(row(evidence_status=status, outcome=outcome), allow_preliminary=True)
                metrics = score(run("PB-N01", "MAN-1", 1, 2, 3), reference.gold)
                self.assertIsNone(metrics["complete_evidence_10"])
                self.assertEqual(reference.null_reasons["complete_evidence_10"], reason)
                self.assertIsNone(metrics["page_recall_10"])

    def test_confirmed_components_preserve_answerability(self):
        approved = row(evidence_status="support_only", outcome="partial", review="approved")
        approved["components"] = [
            {"component_id": "known", "status": "confirmed", "required": True, "answerable": True,
             "alternatives": [[["MAN-1", 1]]]},
            {"component_id": "impossible", "status": "confirmed", "required": True,
             "answerable": False, "alternatives": []},
        ]
        approved["page_judgments"] = [
            {"doc_id": "MAN-1", "page_num": 1, "grade": 2, "status": "confirmed"},
            {"doc_id": "MAN-1", "page_num": 2, "grade": None, "status": "unknown"},
        ]
        gold = adapt_bank_row(approved).gold
        metrics = score(run("PB-N01", "MAN-1", 1, 2), gold)
        self.assertTrue(metrics["complete_evidence_10"])
        self.assertEqual(metrics["page_recall_10"], 1.0)
        approved["components"][1]["status"] = "pending"
        reference = adapt_bank_row(approved)
        self.assertIsNone(score(run("PB-N01", "MAN-1", 1), reference.gold)["complete_evidence_10"])
        self.assertEqual(reference.null_reasons["complete_evidence_10"], "unresolved_required_components")

    def test_overlay_reproduces_frozen_sources_and_keeps_bank_pending(self):
        raw = [json.loads(line) for line in BANK.read_text(encoding="utf-8").splitlines()]
        reproduced = build_gold_v2_overlay(raw, APPROVED / "pilot.json", APPROVED / "answers.json")
        self.assertEqual(reproduced, json.loads(OVERLAY.read_bytes()))
        records = reproduced["records"]
        self.assertEqual(len(records), 12)
        self.assertEqual(sum(len(r["components"]) for r in records), 26)
        self.assertEqual(sum(len(r["added_positive_pages"]) for r in records), 6)
        self.assertTrue(all(r["human_review"]["status"] == "pending" for r in raw))
        overlay = load_gold_v2_overlay(OVERLAY)
        self.assertEqual(set(overlay), {r["bank_id"] for r in records})
        raw_two = next(r for r in raw if r["id"] == "PB-L002")
        linked = adapt_bank_row(raw_two, approved=overlay["PB-L002"])
        self.assertEqual(linked.evidence_scope, "approved_gold_v2")
        self.assertTrue(score(run("PB-L002", "MAN-59", 3, 4), linked.gold)["complete_evidence_10"])
        self.assertFalse(score(run("PB-L002", "MAN-59", 3), linked.gold)["complete_evidence_10"])
        with self.assertRaisesRegex(ValueError, "не соответствует записи"):
            adapt_bank_row(raw_two, approved=overlay["PB-L003"])

    def test_overlay_rejects_tampered_labels(self):
        payload = json.loads(OVERLAY.read_bytes())
        payload["records"][0]["judgments"][0]["grade"] = 0
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "overlay.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Неизвестная версия"):
                load_gold_v2_overlay(path)

    def test_original_regression_retains_reserved_questions(self):
        pilot = json.loads((APPROVED / "pilot.json").read_bytes())
        answers = json.loads((APPROVED / "answers.json").read_bytes())
        for qid in ("11", "12", "14"):
            self.assertIn(qid, {row["q_id"] for row in pilot["questions"]})
        bands = next(a for a in answers["answers"] if a["q_id"] == "14")
        self.assertEqual(bands["answerability"], "needs_clarification")
        self.assertEqual(bands["components"][0]["alternatives"], [[["MAN-71", 20], ["MAN-71", 21]]])


class HumanReviewAdapterTest(unittest.TestCase):
    def test_pending_or_absent_review_has_no_computed_score(self):
        for record in (None, {"status": "pending"}):
            with self.subTest(record=record):
                output = score_human_answer(record)
                self.assertTrue(all(v is None for v in output["scores"].values()))
                self.assertEqual(set(output["null_reasons"].values()), {"pending_human_review"})

    def test_explicit_human_review_delegates_to_existing_metrics(self):
        record = {
            "status": "reviewed", "reviewer": "expert", "review_source": "human",
            "claims": [
                {"correctness": 2, "faithfulness": 1, "cited": True, "citation_correctness": [2]},
                {"correctness": None, "faithfulness": None, "cited": False},
            ],
            "component_ratings": [1, None],
        }
        self.assertEqual(len(adapt_answer_review(record).claims), 2)
        output = score_human_answer(record)
        self.assertEqual(output["scores"]["answer_correctness"], 1)
        self.assertEqual(output["scores"]["faithfulness"], 0.5)
        self.assertEqual(output["scores"]["citation_coverage"], 0.5)
        self.assertIsNone(output["scores"]["clarification_quality"])
        record["review_source"] = "model"
        with self.assertRaisesRegex(ValueError, "человеческого"):
            adapt_answer_review(record)
