"""Tests for the local expert review export."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from yearproj.cp5.review import (
    VisualRelease,
    candidate_digest,
    make_review,
    parse_bbox,
    release_file,
    sha256,
)


class ReviewTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.visual = self.root / "visual"
        self.visual.mkdir()
        self.output = self.root / "review"
        self.pdf = self.root / "manual.pdf"
        self.pdf.write_bytes(b"fixture PDF")
        self.image = self.visual / "page file.jpg"
        self.image.write_bytes(b"fixture image")
        self.digest = sha256(self.pdf)
        page = {
            "doc_id": "MAN-1",
            "page_num": 2,
            "page_id": "MAN-1_manual_p002",
            "status": "rendered",
            "image_path": self.image.name,
            "image_sha256": sha256(self.image),
            "pdf_sha256": self.digest,
        }
        page_file = self.visual / "visual_pages.jsonl"
        page_file.write_text(json.dumps(page) + "\n", encoding="utf-8")
        manifest = {
            "documents": [
                {
                    "doc_id": "MAN-1",
                    "pdf_sha256": self.digest,
                    "pdf_filename": self.pdf.name,
                }
            ],
            "files": {"visual_pages.jsonl": sha256(page_file)},
        }
        (self.visual / "visual_manifest.json").write_text(
            json.dumps(manifest), encoding="utf-8"
        )

    def evidence(self, **updates):
        return {
            "doc_id": "MAN-1",
            "page_num": 2,
            "pdf_sha256": self.digest,
            "bbox": [0.1, 0.2, 0.5, 0.6],
            "type": "diagram",
            "locator": "рисунок 2",
            **updates,
        }

    def row(self):
        return {
            "id": "V001",
            "question": "<script>alert(1)</script>",
            "doc_id": "MAN-1",
            "task": "mixed",
            "modality": "mixed",
            "difficulty": "medium",
            "status": "candidate",
            "reference_answer": "Ответ",
            "required_facts": ["Факт"],
            "evidence_sets": [
                [self.evidence()],
                [self.evidence(bbox=None, type="text")],
            ],
        }

    def test_export_preserves_alternatives_and_sanitizes_text(self):
        release = VisualRelease(self.visual, self.root)
        html_path, csv_path = make_review([self.row()], release, self.output)
        output = html_path.read_text(encoding="utf-8")
        self.assertIn("Комплект 1", output)
        self.assertIn("Комплект 2", output)
        self.assertIn(
            "left:10.000000%;top:20.000000%;width:40.000000%;height:40.000000%", output
        )
        self.assertIn("Доказательство без области", output)
        self.assertIn("../visual/page%20file.jpg", output)
        self.assertIn("../manual.pdf#page=2", output)
        self.assertIn("&lt;script&gt;", output)
        self.assertNotIn("<script>", output)
        with csv_path.open(encoding="utf-8-sig", newline="") as file:
            (item,) = csv.DictReader(file)
            self.assertEqual(item["status"], "candidate")
            self.assertEqual(item["reviewer"], "")
            self.assertEqual(item["candidate_sha256"], candidate_digest(self.row()))
            self.assertEqual(item["visual_pages_sha256"], release.page_index_digest)

    def test_revision_digest_is_key_order_independent_and_detects_changes(self):
        row = self.row()
        self.assertEqual(
            candidate_digest(row), candidate_digest(dict(reversed(row.items())))
        )
        revised = {**row, "reference_answer": "Исправленный ответ"}
        self.assertNotEqual(candidate_digest(revised), candidate_digest(row))

    def test_mismatch_and_unavailable_page(self):
        release = VisualRelease(self.visual)
        with self.assertRaisesRegex(ValueError, "PDF SHA-256 mismatch"):
            release.locate(self.evidence(pdf_sha256="wrong"))
        with self.assertRaisesRegex(ValueError, "no rendered page"):
            release.locate(self.evidence(page_num=10))
        with self.assertRaisesRegex(ValueError, "invalid physical page"):
            release.locate(self.evidence(page_num=2.0))
        with self.assertRaisesRegex(ValueError, "page_id mismatch"):
            release.locate(self.evidence(page_id="MAN-1_other_p002"))
        release.locate(self.evidence(page_id="MAN-1_manual_p002"))
        self.image.write_bytes(b"corrupted")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            VisualRelease(self.visual).locate(self.evidence())

    def test_export_preserves_saved_reviews(self):
        release = VisualRelease(self.visual)
        _, queue = make_review([self.row()], release, self.output)
        queue.write_text("Expert's review", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "already contains a review queue"):
            make_review([self.row()], release, self.output)
        self.assertEqual(queue.read_text(encoding="utf-8"), "Expert's review")

    def test_export_clarification_without_anchor_document(self):
        row = {
            **self.row(),
            "doc_id": None,
            "task": "clarification",
            "evidence_sets": [],
        }
        index, _ = make_review(
            [row], VisualRelease(self.visual, self.root), self.output
        )
        self.assertIn("Комплекты не предложены", index.read_text(encoding="utf-8"))

    def test_duplicate_question_ids_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate question IDs"):
            make_review(
                [self.row(), self.row()], VisualRelease(self.visual), self.output
            )
        self.assertFalse(self.output.exists())

    def test_bbox_bounds_and_invalid_coordinates(self):
        self.assertEqual(parse_bbox((0, 0, 1, 1)), (0, 0, 1, 1))
        for value in (
            None,
            [-0.01, 0, 1, 1],
            [0, 0, 0, 1],
            [0, 0.4, 1, 0.3],
            [False, 0, 1, 1],
            [10**400, 0, 1, 1],
            [0, float("nan"), 1, 1],
            [0, "0.5", 1, 1],
        ):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "bbox"):
                parse_bbox(value)

    def test_release_paths_cannot_escape(self):
        with self.assertRaisesRegex(ValueError, "outside release"):
            release_file(self.visual, "../manual.pdf")


if __name__ == "__main__":
    unittest.main()
