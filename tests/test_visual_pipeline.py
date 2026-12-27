"""Exercise the same publication, cache and audit code on a tiny local PDF."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pymupdf

from yearproj.visual.audit import audit
from yearproj.visual.pipeline import build, config, digest, save


class VisualPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        pdf_path = self.root / "manual.pdf"
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=120, height=90)
            page.insert_text((10, 20), "Fig 1. Valve")
            pdf.new_page(width=90, height=120).set_rotation(90)
            pdf.save(pdf_path)
        identity = {
            "doc_id": "MAN-1",
            "pdf_sha256": digest(pdf_path),
            "status": "ready",
            "reason": None,
        }
        self.docs = [
            {
                **identity,
                "path": str(pdf_path),
                "pages": [
                    {
                        **identity,
                        "page_id": f"MAN-1_manual_p{n:03}",
                        "page_num": n,
                        "text_indexable": n == 1,
                    }
                    for n in (1, 2)
                ],
            }
        ]
        self.settings = config(90)
        self.first = build(self.docs, self.root, self.settings, 1)
        self.manifest = self.root / "visual_manifest.json"

    def test_resume_repair_and_invalidation(self) -> None:
        self.assertEqual(self.first["rendered"], 2)
        report = audit(self.docs, self.root)
        self.assertEqual(report["visual_only"], 1)
        self.assertEqual(report["region_kinds"], {"caption": 1})
        self.assertEqual(build(self.docs, self.root, self.settings, 2)["cache_hits"], 2)
        crop = next((self.root / "regions").rglob("*.png"))
        crop.write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "Invalid artifact"):
            audit(self.docs, self.root)
        again = build(self.docs, self.root, self.settings, 1)
        self.assertEqual(again["cache_hits"], 1)
        self.assertEqual(audit(self.docs, self.root), report)
        next((self.root / ".cache").glob("*.json")).write_bytes(b"{")
        self.assertEqual(build(self.docs, self.root, self.settings, 1)["cache_hits"], 1)
        changed = build(self.docs, self.root, config(72, "png", crops=False), 1)
        self.assertEqual(changed["cache_hits"], 0)
        self.assertNotEqual(changed["manifest_sha256"], self.first["manifest_sha256"])
        self.assertNotIn("regions", audit(self.docs, self.root)["files"])

    def test_geometry_even_when_checksum_updated(self) -> None:
        path = self.root / "visual_regions.jsonl"
        row = json.loads(path.read_bytes())
        row["bbox_px"][2] += 1
        save(path, row)
        with self.assertRaisesRegex(ValueError, "digest"):
            audit(self.docs, self.root)
        manifest = json.loads(self.manifest.read_bytes())
        manifest["files"][path.name] = digest(path)
        save(self.manifest, manifest)
        with self.assertRaisesRegex(ValueError, row["region_id"]):
            audit(self.docs, self.root)

    def test_missing_source_never_reuses_cache(self) -> None:
        self.docs[0].update(status="missing", path=None, reason="unavailable")
        result = build(self.docs, self.root, self.settings, 1)
        self.assertEqual(result["cache_hits"], 0)
        report = audit(self.docs, self.root)
        self.assertFalse(report["complete"])
        self.assertEqual(report["page_statuses"], {"missing": 2})
        self.assertEqual(report["regions"], 0)

    def test_clean_build_independent_of_workers(self) -> None:
        other = self.root / "other"
        run = build(self.docs, other, self.settings, 2)
        self.assertEqual(run["manifest_sha256"], self.first["manifest_sha256"])
        self.assertEqual(audit(self.docs, other), audit(self.docs, self.root))
