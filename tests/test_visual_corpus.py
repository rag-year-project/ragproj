"""Verify physical-page identity, eligibility and PDF integrity in CP5."""

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf

from yearproj.visual.corpus import inventory


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class VisualCorpusTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.data = Path(directory.name)
        self.pdfs = self.data / "pdfs"
        self.v2 = self.data / "jsons/v2"
        self.v21 = self.data / "jsons/v2_1"
        self.review = self.data / "meta/document_review.csv"
        for folder in (self.pdfs, self.v2, self.v21, self.review.parent):
            folder.mkdir(parents=True)

    def make_pdf(self, filename: str, pages: int = 2) -> Path:
        path = self.pdfs / filename
        with pymupdf.open() as pdf:
            for _ in range(pages):
                pdf.new_page()
            pdf.save(path)
        return path

    def document(self, number: int, path: Path, pages: int = 2) -> dict:
        return {
            "doc_id": f"MAN-{number}",
            "filename": f"MAN-{number}_manual.pdf",
            "previous_filename": f"MAN-{number:03d}_manual.pdf",
            "pages_count": pages,
            "sha256": _sha(path),
            "drive_url": f"https://example.test/{number}",
        }

    def write_data(self, documents: list[dict], excluded: str | None = None) -> str:
        def write(path: Path, value: str) -> None:
            path.write_text(value, encoding="utf-8", newline="\n")

        pages = []
        diagnostics = []
        usage = []
        write(self.v2 / "corpus_manifest.json", json.dumps(documents))
        with self.review.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                ["doc_id", "decision", "reason", "evidence_pages", "file_sha256"]
            )
            for document in documents:
                doc_id = document["doc_id"]
                if doc_id == excluded:
                    writer.writerow(
                        [doc_id, "exclude", "Promo", "2", document["sha256"]]
                    )
                usage.append(
                    {
                        "doc_id": doc_id,
                        "physical_page_count": document["pages_count"],
                        "usable_as_filter": doc_id != excluded,
                    }
                )
                # Reverse row order to exercise stable physical ordering.
                for number in range(document["pages_count"], 0, -1):
                    key = {
                        "doc_id": doc_id,
                        "page_id": f"{Path(document['filename']).stem}_p{number:03d}",
                        "page_num": number,
                    }
                    text = "text" if number == 1 else ""
                    pages.append({**key, "text": text, "char_count": len(text)})
                    diagnostics.append(
                        {
                            **key,
                            "indexable_after": bool(text),
                            "text_source": "pymupdf",
                            "visual_review": "diagram_with_visual_labels",
                        }
                    )

        write(
            self.v2 / "corpus_pages.jsonl", "".join(f"{json.dumps(p)}\n" for p in pages)
        )
        write(
            self.v2 / "page_diagnostics.jsonl",
            "".join(f"{json.dumps(d)}\n" for d in diagnostics),
        )
        write(self.v21 / "retrieval_metadata.json", json.dumps(usage))
        for folder in (self.v2, self.v21):
            records = sorted(p for p in folder.iterdir() if p.name != "SHA256SUMS")
            write(
                folder / "SHA256SUMS",
                "".join(f"{_sha(p)}  {p.name}\n" for p in records),
            )
        return _sha(self.v2 / "corpus_pages.jsonl")

    def test_numeric_order_canonical_ids_and_document_review_scope(self) -> None:
        alternate = self.make_pdf("MAN-002_manual.pdf")
        # A conflicting preferred filename must never shadow the exact legacy version.
        (self.pdfs / "MAN-2_manual.pdf").write_bytes(b"other version")
        excluded = self.make_pdf("MAN-19_manual.pdf")
        digest = self.write_data(
            [self.document(19, excluded), self.document(2, alternate)], "MAN-19"
        )
        with patch("yearproj.corpus_rag.V2_SHA256", digest):
            docs = inventory(self.pdfs, self.data)
        ready, rejected = docs
        self.assertEqual([doc["doc_id"] for doc in docs], ["MAN-2", "MAN-19"])
        self.assertEqual(ready["status"], "ready")
        self.assertEqual(ready["source_filename"], alternate.name)
        self.assertEqual(ready["actual_pdf_sha256"], _sha(alternate))
        self.assertEqual(
            [row["page_id"] for row in ready["pages"]],
            ["MAN-2_manual_p001", "MAN-2_manual_p002"],
        )
        self.assertEqual(
            [row["text_indexable"] for row in ready["pages"]], [True, False]
        )
        self.assertEqual([row["status"] for row in ready["pages"]], ["ready", "ready"])
        self.assertEqual(ready["pages"][1]["pdf_sha256"], ready["pdf_sha256"])
        self.assertEqual(rejected["status"], "excluded")
        self.assertEqual(rejected["source_status"], "ready")
        self.assertEqual(rejected["exclusion_evidence_pages"], [2])
        self.assertEqual([row["status"] for row in rejected["pages"]], ["excluded"] * 2)

    def test_unavailable_document_statuses_preserve_expected_pages(self) -> None:
        missing_path = self.make_pdf("MAN-1_manual.pdf")
        different_path = self.make_pdf("MAN-2_manual.pdf")
        broken_path = self.pdfs / "MAN-3_manual.pdf"
        broken_path.write_bytes(b"%PDF-1.6\ninvalid cross-reference")
        count_path = self.make_pdf("MAN-4_manual.pdf", pages=1)
        docs = [
            self.document(1, missing_path),
            self.document(2, different_path),
            self.document(3, broken_path),
            self.document(4, count_path),
        ]
        missing_path.unlink()
        different_path.write_bytes(b"different version")
        digest = self.write_data(docs)
        with patch("yearproj.corpus_rag.V2_SHA256", digest):
            result = inventory(self.pdfs, self.data)
        self.assertEqual(
            [doc["status"] for doc in result],
            ["missing", "mismatch", "corrupt", "mismatch"],
        )
        self.assertEqual(result[1]["actual_pdf_sha256"], _sha(different_path))
        self.assertEqual(result[3]["actual_pdf_page_count"], 1)
        self.assertTrue(all(len(doc["pages"]) == 2 and doc["reason"] for doc in result))

    def test_rejects_stale_review_and_modified_v2(self) -> None:
        path = self.make_pdf("MAN-19_manual.pdf")
        digest = self.write_data([self.document(19, path)], "MAN-19")
        with patch("yearproj.corpus_rag.V2_SHA256", digest):
            review_text = self.review.read_text(encoding="utf-8")
            self.review.write_text(
                review_text.replace(_sha(path), "0" * 64), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "different PDF version"):
                inventory(self.pdfs, self.data)
            with (self.v2 / "corpus_pages.jsonl").open("a", encoding="utf-8") as stream:
                stream.write("{}\n")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                inventory(self.pdfs, self.data)


if __name__ == "__main__":
    unittest.main()
