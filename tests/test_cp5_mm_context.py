import base64
import tempfile
import unittest
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from PIL import Image

from yearproj.cp5.mm_context import build


class MultimodalContextTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        pages = []
        for i in (1, 2):
            path = self.root / f"{i}.jpg"
            with Image.new("RGB", (240, 120), color=(255 // i, 50 * i, 0)) as image:
                image.save(path)
            pages.append(
                {
                    "doc_id": "MAN-1",
                    "page_num": i,
                    "page_id": f"manual-{i}",
                    "pdf_sha256": "f" * 64,
                    "status": "rendered",
                    "image_path": path.name,
                    "image_sha256": sha256(path.read_bytes()).hexdigest(),
                }
            )
        self.pages = {(page["doc_id"], page["page_num"]): page for page in pages}
        self.ctx = [
            {
                **{
                    name: page[name]
                    for name in ("doc_id", "page_num", "image_path", "image_sha256")
                },
                "text": "абв" if i == 0 else "гдежзиклмнопр",
                "regions": [[0.1, 0.2, 0.5, 0.7], [0.2, 0.2, 0.95, 0.9]],
            }
            for i, page in enumerate(pages)
        ]

    @staticmethod
    def image_size(entry):
        header, data = entry["image_url"].split(",", 1)
        assert header == "data:image/jpeg;base64"
        with Image.open(BytesIO(base64.b64decode(data, validate=True))) as image:
            return image.size

    def test_mixed_context_preserves_both_pages_and_respects_budgets(self):
        record = {"id": "Q1", "question": "пример", "contexts": self.ctx}
        evidence = build(
            record, self.pages, self.root, max_chars=10, max_pixels=700, max_images=4
        )
        self.assertEqual(len(evidence), 6)
        self.assertEqual([x["id"] for x in evidence], [f"E{i}" for i in range(1, 7)])
        self.assertEqual(
            [(x["page_num"], x["kind"]) for x in evidence],
            [
                (1, "text"),
                (1, "page"),
                (1, "crop"),
                (2, "text"),
                (2, "page"),
                (2, "crop"),
            ],
        )
        for entry in evidence:
            page = self.pages[(entry["doc_id"], entry["page_num"])]
            self.assertEqual(entry["page_id"], page["page_id"])
            self.assertEqual(entry["pdf_sha256"], page["pdf_sha256"])
            if entry["kind"] == "text":
                self.assertIsNone(entry["visual_id"])
                self.assertIsNone(entry["image_sha256"])
            else:
                self.assertEqual(entry["image_sha256"], page["image_sha256"])
            if entry["kind"] == "crop":
                self.assertEqual(entry["bbox"], [0.1, 0.2, 0.5, 0.7])
                self.assertEqual(entry["region_id"], entry["visual_id"])
                self.assertIn(":predicted:", entry["region_id"])
        self.assertEqual([len(x["text"]) for x in evidence if x["text"]], [3, 7])
        sizes = [self.image_size(entry) for entry in evidence if entry["image_url"]]
        self.assertLessEqual(sum(w * h for w, h in sizes), 700)
        self.assertGreater(sizes[0][0] * sizes[0][1], sizes[1][0] * sizes[1][1])
        self.assertEqual(
            build(
                record,
                self.pages,
                self.root,
                max_chars=10,
                max_pixels=700,
                max_images=4,
            ),
            evidence,
        )

    def test_text_and_image_ablation_share_identical_physical_pages(self):
        textual = [
            {k: entry[k] for k in ("doc_id", "page_num", "text")} for entry in self.ctx
        ]
        visual = [
            {k: entry[k] for k in ("doc_id", "page_num", "image_path", "image_sha256")}
            for entry in self.ctx
        ]
        mixed = [{**t, **v} for t, v in zip(textual, visual, strict=True)]
        a = build({"contexts": textual}, self.pages, self.root, max_chars=2)
        b = build({"contexts": visual}, self.pages, self.root)
        c = build({"contexts": mixed}, self.pages, self.root, max_chars=2)
        self.assertEqual([x["page_id"] for x in a], [x["page_id"] for x in b])
        self.assertEqual([x["text"] for x in a], ["а", "г"])
        self.assertEqual(
            [x["image_url"] for x in c if x["kind"] == "page"],
            [x["image_url"] for x in b],
        )
        self.assertEqual([x["text"] for x in c if x["kind"] == "text"], ["а", "г"])

    def test_image_selection_favors_full_pages_even_with_more_crops(self):
        result = build(
            {"contexts": self.ctx}, self.pages, self.root, max_images=2, max_pixels=2
        )
        self.assertEqual(
            [self.image_size(x) for x in result if x["image_url"]], [(1, 1), (1, 1)]
        )
        self.assertEqual(build({"contexts": []}, {}, self.root), [])
        self.assertEqual(build({"contexts": self.ctx}, {}, self.root, max_pages=0), [])
        self.assertEqual(
            build(
                {"contexts": self.ctx}, self.pages, self.root, max_pixels=0, max_chars=0
            ),
            [],
        )

    def test_provenance_and_asset_integrity(self):
        with self.assertRaisesRegex(ValueError, "provenance"):
            build({"contexts": self.ctx}, {}, self.root)
        with self.assertRaisesRegex(ValueError, "repeated"):
            build({"contexts": [self.ctx[0]] * 2}, self.pages, self.root)
        stale = {**self.ctx[0], "image_sha256": "0" * 64}
        with self.assertRaisesRegex(ValueError, "reference"):
            build({"contexts": [stale]}, self.pages, self.root)
        outside = {**self.ctx[0], "image_path": "../untrusted.jpg"}
        pages = {
            ("MAN-1", 1): {**self.pages["MAN-1", 1], "image_path": "../untrusted.jpg"}
        }
        with self.assertRaisesRegex(ValueError, "leaves"):
            build({"contexts": [outside]}, pages, self.root)
        bad_box = {**self.ctx[0], "regions": [[0.5, 1, 0.1, 1]]}
        with self.assertRaisesRegex(ValueError, "crop box"):
            build({"contexts": [bad_box]}, self.pages, self.root)
        (self.root / self.ctx[0]["image_path"]).write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "digest"):
            build({"contexts": self.ctx}, self.pages, self.root)


if __name__ == "__main__":
    unittest.main()
