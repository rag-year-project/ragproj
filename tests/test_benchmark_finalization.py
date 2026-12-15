import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.finalize_benchmark import (
    METHODS,
    candidates,
    check_splits,
    decisions,
    diagnose,
    reference,
    validate_runs,
    write_csv,
)
from yearproj.evaluation.evaluation_pipeline import RankedRun, score
from yearproj.retrieval.retrieval_contract import RankedHit
from yearproj.retrieval.staged_retrieval import Query


class BenchmarkFinalizationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank, cls.gold, queue = candidates()
        cls.queue = {item["id"]: item for item in queue}

    def test_partition(self):
        self.assertEqual(len(self.bank), 184)
        self.assertEqual(len(self.gold), 12)
        self.assertEqual(self.gold.keys() & self.queue.keys(), set())
        self.assertEqual(self.gold.keys() | self.queue.keys(), self.bank.keys())
        self.assertEqual(self.queue["PB-L112"]["duplicate_of"], "PB-L028")
        with self.assertRaises(ValueError):
            check_splits(
                {
                    "a": self.bank["PB-L028"],
                    "b": {**self.bank["PB-L028"], "split": "development"},
                }
            )

    def test_alternatives(self):
        gold = reference(self.queue["PB-L097"])
        for pages, expected in [
            ([19], False),
            ([20], False),
            ([19, 20], True),
            ([109], True),
            ([], False),
        ]:
            run = RankedRun(
                gold.q_id, tuple(RankedHit("MAN-69", p, 1.0) for p in pages)
            )
            values = score(run, gold, allow_proposed=True)
            self.assertIsNone(values["page_recall_10"])
            self.assertEqual(values["complete_evidence_10"], expected)

    def test_proposed_and_scope(self):
        gold = reference(self.queue["PB-N65-1"])
        index = {("MAN-65", 6), ("MAN-65", 11)}
        for scope, pages, expected in [
            (set(), [], "routing"),
            ({"MAN-65"}, [], "page"),
            ({"MAN-65"}, [6], "partial"),
            ({"MAN-65"}, [6, 11], "complete"),
        ]:
            run = RankedRun(
                gold.q_id,
                tuple(RankedHit("MAN-65", p, 1.0) for p in pages),
                (),
                frozenset(scope),
            )
            self.assertIsNone(score(run, gold)["page_recall_10"])
            values = score(run, gold, allow_proposed=True)
            self.assertEqual(values["page_recall_10"], len(pages) / 2)
            self.assertEqual(diagnose(gold, run, values, index), expected)

    def test_votes(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "votes.csv"
            queue = list(self.queue.values())
            vote = {
                **self.queue["PB-L028"],
                "reviewer": "fixture",
                "decision": "approved",
                "comment": "fixture",
                "date": "2026-12-10",
            }
            write_csv(path, [vote])
            self.assertIn("PB-L028", decisions(path, queue))
            for invalid in [
                dict(vote, answer="changed"),
                dict(vote, reviewer=""),
                dict(vote, decision="unknown"),
                {**vote, **{k: v for k, v in self.queue["PB-L067"].items() if v != ""}},
            ]:
                write_csv(path, [invalid])
                with self.assertRaises(ValueError):
                    decisions(path, queue)

    def test_cache(self):
        q = "PB-L028"
        bank = {q: self.bank[q]}
        rows = [
            {**bank[q], "method": method, "query": asdict(Query(bank[q]["question"]))}
            for method in METHODS
        ]
        validate_runs(rows, bank)
        for invalid in (
            rows[:-1],
            rows + rows[:1],
            [dict(rows[0], split="development"), *rows[1:]],
        ):
            with self.assertRaises(ValueError):
                validate_runs(invalid, bank)
        rows[0]["query"]["model"] = "leak"
        with self.assertRaises(ValueError):
            validate_runs(rows, bank)
