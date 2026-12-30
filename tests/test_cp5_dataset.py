import copy
import tempfile
import unittest
from pathlib import Path

from yearproj.cp5.dataset import (
    Document,
    load_jsonl,
    normalize_question,
    public_audit,
    validate,
)


class DatasetValidationTest(unittest.TestCase):
    def setUp(self):
        self.docs = {
            "MAN-1": Document(4, "a" * 64, "Example", "Controller", "MAN-1_controller"),
            "MAN-2": Document(4, "b" * 64, "Example", "Controller"),
            "MAN-3": Document(4, "a" * 64, "Example", "Controller"),
        }
        self.item = {
            "id": "test-item",
            "split": "development",
            "task": "multi_page",
            "doc_id": "MAN-1",
            "modality": "mixed",
            "difficulty": "medium",
            "question": "Что означает выноска на диаграмме?",
            "reference_answer": "На диаграмме изображён экран.",
            "required_facts": ["Изображён экран."],
            "visual_required": True,
            "status": "candidate",
            "evidence_sets": [
                [
                    {
                        "doc_id": "MAN-1",
                        "page_num": 1,
                        "type": "diagram",
                        "bbox": [0.1, 0.1, 0.5, 0.5],
                        "locator": "Screen",
                    },
                    {
                        "doc_id": "MAN-1",
                        "page_num": 2,
                        "type": "text",
                        "bbox": None,
                        "locator": "Description",
                    },
                ],
            ],
        }

    def other_split(self, doc_id: str) -> dict:
        other = copy.deepcopy(self.item)
        other.update(
            doc_id=doc_id,
            id="other-item",
            split="validation",
            question="Что обозначает пунктир?",
        )
        for region in other["evidence_sets"][0]:
            region["doc_id"] = doc_id
        return other

    def test_multi_page_accepts_two_distinct_alternatives(self):
        alternate = copy.deepcopy(self.item["evidence_sets"][0])
        alternate[0]["page_num"] = 3
        self.item["evidence_sets"].append(alternate)
        validate([self.item], self.docs)

    def test_multi_page_rejects_partially_supported_alternative(self):
        self.item["evidence_sets"].append([self.item["evidence_sets"][0][0]])
        with self.assertRaisesRegex(ValueError, "at least two pages"):
            validate([self.item], self.docs)

    def test_bbox_rejects_invalid_coordinates(self):
        for invalid in (
            [0, 0, 1, True],
            [0, 0, 1, float("nan")],
            [0, 0, 1.01, 1],
            [0.1, 0.3, 0.8, 0.3],
            [0.8, 0.3, 0.1, 0.5],
            [0, 0, "1", 1],
            [0, 0, 1],
            None,
        ):
            with self.subTest(invalid=invalid):
                self.item["evidence_sets"][0][0]["bbox"] = invalid
                with self.assertRaisesRegex(ValueError, "bbox"):
                    validate([self.item], self.docs)

    def test_rejects_invalid_page(self):
        for invalid in (0, 5, "1", True):
            with self.subTest(invalid=invalid):
                self.item["evidence_sets"][0][0]["page_num"] = invalid
                with self.assertRaisesRegex(ValueError, "physical page"):
                    validate([self.item], self.docs)

    def test_rejects_pdf_revision_mismatch(self):
        self.item["evidence_sets"][0][0]["pdf_sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "revision mismatch"):
            validate([self.item], self.docs)

    def test_checks_page_id_against_manifest_filename(self):
        area = self.item["evidence_sets"][0][0]
        area["page_id"] = "MAN-1_other_controller_p001"
        with self.assertRaisesRegex(ValueError, "page_id is incompatible"):
            validate([self.item], self.docs)
        area["page_id"] = "MAN-1_controller_p001"
        validate([self.item], self.docs)

    def test_rejects_normalized_duplicate_questions(self):
        other = self.other_split("MAN-2")
        other["question"] = " Что  означает ВЫНОСКА на диаграмме !"
        with self.assertRaisesRegex(ValueError, "duplicate of test-item"):
            validate([self.item, other], self.docs)
        self.assertEqual(normalize_question(" Ёлка № １ "), "елка no 1")

    def test_rejects_split_overlaps_by_id_hash_and_family(self):
        with self.assertRaisesRegex(ValueError, "document MAN-1"):
            validate([self.item, self.other_split("MAN-1")], self.docs)
        with self.assertRaisesRegex(ValueError, "PDF SHA-256"):
            validate([self.item, self.other_split("MAN-3")], self.docs)
        same_family = {"MAN-1": "series-A", "MAN-2": " SERIES-a "}
        with self.assertRaisesRegex(ValueError, "device family series-a"):
            validate(
                [self.item, self.other_split("MAN-2")],
                self.docs,
                family_by_doc=same_family,
            )

    def test_family_map_must_cover_evidence_documents(self):
        self.item["evidence_sets"][0][1]["doc_id"] = "MAN-2"
        with self.assertRaisesRegex(ValueError, "MAN-2 is missing"):
            validate([self.item], self.docs, family_by_doc={"MAN-1": "family-A"})

    def test_release_requires_approval_with_reviewer_and_date(self):
        with self.assertRaisesRegex(ValueError, "requires approved"):
            validate([self.item], self.docs, require_review=True)
        self.item["status"] = "approved"
        with self.assertRaisesRegex(ValueError, "human_review.reviewer"):
            validate([self.item], self.docs, require_review=True)
        self.item["human_review"] = {
            "reviewer": "Example reviewer",
            "date": "2026-12-27",
        }
        validate([self.item], self.docs, require_review=True)

    def test_abstention_can_have_no_positive_evidence(self):
        self.item.update(
            task="insufficient_evidence",
            modality="text",
            visual_required=False,
            reference_answer="Данных нет.",
            required_facts=[],
            evidence_sets=[],
            doc_id=None,
        )
        validate([self.item], self.docs)

    def test_error_reports_jsonl_source_and_line(self):
        with tempfile.TemporaryDirectory() as output:
            path = Path(output) / "dataset.jsonl"
            path.write_text("{}\n[\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "dataset.jsonl:2: invalid JSON"):
                load_jsonl(path)

    def test_public_audit_identifies_prior_question_and_page(self):
        prior = copy.deepcopy(self.item)
        prior.update(
            id="prior", coverage_doc_id="MAN-1", human_review={"status": "pending"}
        )
        audit = public_audit([self.item], self.docs, [prior], [])
        self.assertEqual(audit["exact_prior_matches"], ["test-item"])
        self.assertEqual(audit["cp5_vs_prior"][0]["cosine"], 1.0)
        self.assertEqual(
            audit["pilot"]["development"]["overlap_pages"], [("MAN-1", 1), ("MAN-1", 2)]
        )

    def test_public_audit_rejects_private_rows_before_analysis(self):
        with self.assertRaisesRegex(ValueError, "development and validation only"):
            public_audit([{"split": "test"}], self.docs, [], [])

    def test_public_audit_separates_gold_positives_and_source_overlap(self):
        gold = [
            {
                "q_id": "1",
                "strict_target_doc": "MAN-3",
                "question": self.item["question"],
                "question_original": "Original wording",
                "judgments": [
                    {
                        "doc_id": "MAN-1",
                        "page_num": 1,
                        "grade": 2,
                        "status": "confirmed",
                    },
                    {
                        "doc_id": "MAN-1",
                        "page_num": 2,
                        "grade": 1,
                        "status": "confirmed",
                    },
                ],
            }
        ]
        audit = public_audit(
            [self.item],
            self.docs,
            [],
            gold,
            family_by_doc={"MAN-1": "series-A", "MAN-3": " Series-a "},
        )
        self.assertEqual(audit["gold"]["overlap_positive_pages"], [("MAN-1", 1)])
        self.assertEqual(audit["gold"]["overlap_pdf_sha256"], ["a" * 64])
        self.assertEqual(audit["gold"]["overlap_families"], ["series-a"])
        self.assertEqual(audit["exact_prior_pairs"], {"test-item": ["Gold-1-question"]})
