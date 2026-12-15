"""Проверка допуска GPU-прогона по журналам и ручным решениям."""

import hashlib
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    from verify_rag_gpu_review import verify_review
finally:
    sys.path.pop(0)


class GpuReviewTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.protocol = self.directory / "protocol.json"
        self.runtime = {"model_revision": "example"}
        (self.directory / "runtime.json").write_text(
            json.dumps(self.runtime), encoding="utf-8"
        )
        self.protocol.write_text(
            json.dumps(
                {
                    "oracle": [
                        {"id": "q1", "category": "fact"},
                        {"id": "q2", "category": "visual"},
                    ],
                    "working": [
                        {"id": "q1", "category": "fact"},
                        {"id": "q2", "category": "visual"},
                    ],
                }
            ),
            encoding="utf-8",
        )

    def journal(self, phase, statuses):
        path = self.directory / f"{phase}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            for index, status in enumerate(statuses, 1):
                row = {
                    "q_id": f"q{index}",
                    "response": {"status": status},
                    "technical_error": None,
                    "run_configuration": {"runtime": self.runtime},
                }
                stream.write(json.dumps(row) + "\n")
        return path

    def review(self, phase, journal, *, notes):
        (self.directory / f"{phase}-review.json").write_text(
            json.dumps(
                {
                    "reviewer": "test fixture",
                    "journal_sha256": hashlib.sha256(journal.read_bytes()).hexdigest(),
                    "decisions": {
                        qid: {"approved": True, "notes": notes} for qid in ("q1", "q2")
                    },
                }
            ),
            encoding="utf-8",
        )

    def test_valid_json_and_matching_hash_need_substantive_review(self):
        journal = self.journal("oracle", ["partial", "needs_clarification"])
        with self.assertRaises(FileNotFoundError):
            verify_review("oracle", self.directory, self.protocol)
        self.review("oracle", journal, notes="")
        with self.assertRaisesRegex(ValueError, "обоснованием"):
            verify_review("oracle", self.directory, self.protocol)

    def test_oracle_cannot_pass_without_claims_for_resolvable_case(self):
        journal = self.journal(
            "oracle", ["needs_clarification", "insufficient_evidence"]
        )
        self.review("oracle", journal, notes="test fixture")
        with self.assertRaisesRegex(ValueError, "статус Oracle вне протокола"):
            verify_review("oracle", self.directory, self.protocol)

    def test_working_review_binds_prefix_and_runtime(self):
        journal = self.journal("working", ["answered", "insufficient_evidence"])
        self.review("working", journal, notes="test fixture")
        with journal.open("ab") as stream:
            stream.write(b'{"q_id":"q3"}\n')
        verify_review("working", self.directory, self.protocol)
        (self.directory / "runtime.json").write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "изменился runtime"):
            verify_review("working", self.directory, self.protocol)
