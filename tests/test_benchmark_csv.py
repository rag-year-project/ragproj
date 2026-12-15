"""Семантика страниц предварительной командной разметки PR №10."""

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from yearproj.evaluation.benchmark_csv import load_benchmark
from yearproj.evaluation.evaluation_pipeline import RankedRun, score
from yearproj.retrieval.retrieval_contract import RankedHit


class BenchmarkTests(unittest.TestCase):
    """Проверить группы, взаимозаменяемость, статус и физические ключи."""

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "benchmark.csv"
        rows = []
        for q_id, split, status, review, semantics, primary, alternatives in (
            ("1", "train", "confirmed", "team_approved", "approved_relevance_set", [1, 2], []),
            ("2", "test", "unverified", "pdf_checked", "required_pages", [3, 4], []),
            ("3", "test", "unverified", "pdf_checked", "required_pages", [5], [6]),
            ("4", "test", "unverified", "needs_review", "", [], []),
        ):
            row = {"q_id": q_id, "split": split, "doc_id": "MAN-1", "annotation_status": status,
                       "review_status": review, "question_type": "Table", "page_semantics": semantics}
            for name, pages in (("target", primary), ("alternative", alternatives)):
                row[f"{name}_pages"] = json.dumps(pages)
                row[f"{name}_page_ids"] = json.dumps([f"page_{n}" for n in pages])
            rows.append(row)
        with self.path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)

    def test_default_only_accepts_team_approved(self):
        self.assertEqual([x.q_id for x in load_benchmark(self.path, annotated_only=True)], ["1"])
        refs = load_benchmark(self.path)
        self.assertIsNone(refs[0].groups)
        self.assertIsNone(score(RankedRun("2", ()), refs[1])["page_recall_10"])

    def test_joint_and_alternative_pages_are_distinct(self):
        joint, alternative = load_benchmark(self.path, split="test", draft=True, annotated_only=True)
        report = score(RankedRun("2", (RankedHit("MAN-1", 3, 1),)), joint, allow_proposed=True)
        self.assertEqual(report["page_recall_10"], 0.5)
        self.assertFalse(report["complete_evidence_10"])
        hits = (RankedHit("MAN-1", 6, 1), RankedHit("MAN-1", 5, 0.5))
        report = score(RankedRun("3", hits), alternative, allow_proposed=True)
        self.assertEqual(report["page_recall_1"], 1)
        self.assertEqual(report["page_ap_10"], 1)
        self.assertEqual(report["known_precision_5"], 0.2)
        self.assertEqual(report["judged_fraction_5"], 1)
        self.assertTrue(report["complete_evidence_1"])

    def test_page_id_is_checked(self):
        keys = {("MAN-1", i): f"page_{i}" for i in range(1, 7)}
        self.assertEqual(len(load_benchmark(self.path, page_ids=keys)), 4)
        keys["MAN-1", 1] = "wrong"
        with self.assertRaises(ValueError):
            load_benchmark(self.path, page_ids=keys)
