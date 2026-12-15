import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.finalize_benchmark import (
    AI_STAGES,
    ai_reviews,
    apply_ai_review,
    candidates,
    decisions,
    export_ai,
    write_csv,
)
from yearproj.evaluation.pilot_evaluation import adapt_bank_row


class AIReviewTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank, cls.gold, cls.base = candidates()
        cls.reviews = ai_reviews()
        cls.queue = apply_ai_review(cls.bank, cls.base, cls.reviews)
        cls.by_id = {r["id"]: r for r in cls.queue}

    def test_partition_and_evidence(self):
        self.assertEqual(len(self.queue), 172)
        self.assertEqual(set(self.by_id), set(self.bank) - set(self.gold))
        self.assertEqual(self.by_id["PB-L112"]["stage"], "ai_rejected")
        self.assertEqual(self.by_id["PB-N71-1"]["stage"], "ai_approved")
        self.assertEqual(
            {q for q, r in self.by_id.items() if r["stage"] not in AI_STAGES},
            {"PB-L112", "PB-L051", "PB-L067"},
        )
        self.assertEqual(self.by_id["PB-L050"]["page_sets"], "[[5,6]]")
        for q, sets in [
            ("PB-L097", [[19, 20], [109]]),
            ("PB-L040", [[42, 43]]),
            ("PB-L103", [[9, 19]]),
        ]:
            self.assertEqual(json.loads(self.by_id[q]["page_sets"]), sets)
            self.assertEqual(self.by_id[q]["stage"], "ai_corrected")

    def test_manufacturer_sources(self):
        sources = json.loads(
            Path(
                "data/meta/benchmark_finalization/manufacturer_sources.json"
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(len(sources), 6)
        ids = [q for doc in sources.values() for q in doc["questions"]]
        self.assertEqual(len(set(ids)), 9)
        for doc, source in sources.items():
            for q in source["questions"]:
                row = self.by_id[q]
                self.assertEqual(row["doc"], doc)
                self.assertEqual(row["pdf_sha256"], source["corpus_sha256"])
                self.assertEqual(row["stage"] in AI_STAGES, "matched_pdf" in source)
        replacements = [
            json.loads(line)
            for line in Path("data/meta/benchmark_finalization/replacements.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        self.assertEqual({r["replaces"] for r in replacements}, {"PB-L051", "PB-L067"})
        for r in replacements:
            self.assertNotIn(r["id"], self.bank)
            self.assertEqual(r["human_review"]["status"], "pending")
            self.assertNotEqual(r["question"], self.bank[r["replaces"]]["question"])

    def test_export_is_preliminary(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            export_ai(self.queue, self.bank, root)
            records = list(
                map(
                    json.loads,
                    (root / "ai_reviewed.jsonl")
                    .read_text(encoding="utf-8")
                    .splitlines(),
                )
            )
            self.assertEqual(
                {r["id"] for r in records},
                {r["id"] for r in self.queue if r["stage"] in AI_STAGES},
            )
            for record in records:
                self.assertEqual(record["human_review"]["status"], "pending")
                self.assertEqual(
                    record["question"], self.bank[record["id"]]["question"]
                )
                self.assertIsNone(adapt_bank_row(record).gold.groups)
                self.assertTrue(
                    adapt_bank_row(record, allow_preliminary=True).gold.groups
                )

    def test_invalid_review(self):
        for invalid in [
            {"sets": [[0]]},
            {"sets": [[True]]},
            {"reason": ""},
            {"question": "changed"},
            {"status": "human"},
        ]:
            reviews = {
                **self.reviews,
                "PB-L040": {**self.reviews["PB-L040"], **invalid},
            }
            with self.assertRaises(ValueError):
                apply_ai_review(self.bank, self.base, reviews)

    def test_human_import_is_bound_to_version(self):
        with TemporaryDirectory() as name:
            path = Path(name) / "fixture.csv"
            vote = dict(
                self.by_id["PB-L040"],
                decision="approved",
                reviewer="fixture",
                date="2026-12-13",
                comment="fixture",
            )
            write_csv(path, [vote])
            self.assertIn("PB-L040", decisions(path, self.queue))
            with self.assertRaises(ValueError):
                decisions(path, self.base)
            write_csv(
                path,
                [
                    dict(
                        self.by_id["PB-L067"],
                        decision="approved",
                        reviewer="fixture",
                        date="2026-12-13",
                        comment="fixture",
                    )
                ],
            )
            with self.assertRaises(ValueError):
                decisions(path, self.queue)
