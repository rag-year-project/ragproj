import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf

from yearproj.visual.layout import _store, extract_regions, pixel_box


class VisualLayoutTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.document = pymupdf.open()
        self.addCleanup(self.document.close)

    def raster(self, page, dpi=72):
        pix = page.get_pixmap(dpi=dpi)
        pix.save(self.root / "page.png")
        return {
            "page_id": "MAN-1_test_p001",
            "doc_id": "MAN-1",
            "page_num": 1,
            "pdf_sha256": "0" * 64,
            "image_path": "page.png",
            "width_px": pix.width,
            "height_px": pix.height,
        }

    def assert_artifact(self, record, name):
        path = self.root / record[f"{name}_path"]
        self.assertEqual(
            hashlib.sha256(path.read_bytes()).hexdigest(), record[f"{name}_sha256"]
        )
        return path

    def test_shared_xobject_reuse_and_windows_replace_race(self):
        relative = Path("embedded/data.png")
        target = self.root / relative

        def concurrent_writer(_temporary, destination):
            destination.write_bytes(b"same")
            raise PermissionError("open in another worker")

        with patch(
            "yearproj.visual.layout.os.replace", side_effect=concurrent_writer
        ) as replace:
            row = _store(self.root, relative, b"same", "embedded")
            self.assertEqual(row, _store(self.root, relative, b"same", "embedded"))
            self.assertEqual(replace.call_count, 1)
            with self.assertRaises(PermissionError):
                _store(self.root, relative, b"different", "embedded")
        self.assertEqual(target.read_bytes(), b"same")
        self.assertEqual(list(target.parent.iterdir()), [target])

    def test_dense_graphics_split_on_whitespace(self):
        page = self.document.new_page(width=220, height=240)
        for i in range(510):
            x = 20 + i % 51
            y = 10 + (i // 255) * 120
            page.draw_line((x, y), (x + 40, y + 60))
        record = self.raster(page)
        regions = extract_regions(page, self.root, record, crops=True, overlay=False)
        self.assertEqual(record["layout"]["vectors"], "dense_vector_bands")
        self.assertEqual(
            [r["bbox_px"] for r in regions], [[20, 10, 110, 70], [20, 130, 110, 190]]
        )
        for region in regions:
            self.assertEqual(region["evidence_level"], "heuristic")
            self.assert_artifact(region, "crop")

    def test_rotated_cropbox_and_crop_pixels(self):
        page = self.document.new_page(width=240, height=160)
        page.draw_rect((50, 30, 90, 60), color=None, fill=(1, 0, 0))
        page.set_cropbox(pymupdf.Rect(20, 10, 220, 130))
        expected = {
            0: [30, 20, 70, 50],
            90: [70, 30, 100, 70],
            180: [130, 70, 170, 100],
            270: [20, 130, 50, 170],
        }
        for rotation, box in expected.items():
            with self.subTest(rotation=rotation):
                page.set_rotation(rotation)
                record = self.raster(page)
                (region,) = extract_regions(
                    page, self.root, record, crops=True, overlay=True
                )
                self.assertEqual(region["bbox_pt"], box)
                self.assertEqual(region["bbox_px"], box)
                self.assertTrue(all(0 <= coord <= 1 for coord in region["bbox_norm"]))
                crop = pymupdf.Pixmap(str(self.assert_artifact(region, "crop")))
                x0, y0, x1, y1 = box
                self.assertEqual((crop.width, crop.height), (x1 - x0, y1 - y0))
                self.assertEqual(crop.pixel(5, 5), (255, 0, 0))
                overlay = pymupdf.Pixmap(
                    str(self.assert_artifact(record["layout"], "overlay"))
                )
                self.assertEqual(
                    (overlay.width, overlay.height),
                    (record["width_px"], record["height_px"]),
                )
                self.assertNotEqual(overlay.pixel(x0, y0), (255, 0, 0))

    def test_ids_are_independent_of_resolution_and_crops(self):
        page = self.document.new_page(width=110.25, height=110.75)
        page.draw_rect((20, 20, 70, 70), color=None, fill=(0, 0, 1))
        first = self.raster(page, dpi=137)
        second = self.raster(page, dpi=201)
        (old,) = extract_regions(page, self.root, first, crops=False, overlay=False)
        (new,) = extract_regions(page, self.root, second, crops=True, overlay=False)
        self.assertEqual(old["region_id"], new["region_id"])
        self.assertEqual(old["bbox_norm"], new["bbox_norm"])
        self.assertNotEqual(old["bbox_px"], new["bbox_px"])
        self.assertNotIn("crop_path", old)
        self.assertIn("crop_path", new)
        self.assertEqual(pixel_box((0.0, 0.0, 1.0, 1.0), 19, 17), [0, 0, 19, 17])

    def test_raster_occurrences_and_original_asset(self):
        page = self.document.new_page(width=300, height=200)
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 20, 20), False)
        pix.clear_with(120)
        xref = page.insert_image((20, 15, 100, 60), pixmap=pix, keep_proportion=False)
        page.insert_image((170, 70, 250, 140), xref=xref, keep_proportion=False)
        page.set_cropbox(pymupdf.Rect(50, 0, 290, 200))
        record = self.raster(page)
        self.assertFalse(page.get_text().strip())
        regions = extract_regions(page, self.root, record, crops=True, overlay=False)
        self.assertEqual(
            [r["kind"] for r in regions], ["embedded_image", "embedded_image"]
        )
        self.assertEqual(regions[0]["bbox_px"], [0, 15, 50, 60])
        self.assertEqual(regions[1]["bbox_px"], [120, 70, 200, 140])
        self.assertEqual(regions[0]["embedded_path"], regions[1]["embedded_path"])
        self.assertNotEqual(regions[0]["region_id"], regions[1]["region_id"])
        for region in regions:
            self.assertEqual(region["evidence_level"], "pdf_object")
            self.assertEqual(region["pdf_image_xref"], xref)
            self.assert_artifact(region, "embedded")
            self.assert_artifact(region, "crop")

    def test_geometric_table_plot_and_diagram_candidates(self):
        page = self.document.new_page(width=400, height=400)
        for x in (20, 70, 120):
            page.draw_line((x, 30), (x, 90))
        for y in (30, 60, 90):
            page.draw_line((20, y), (120, y))
        for row in range(2):
            for col in range(2):
                page.insert_text((25 + 50 * col, 50 + 30 * row), "X")
        page.draw_line((160, 120), (160, 40))
        page.draw_line((160, 120), (270, 120))
        page.draw_polyline([(160, 110), (200, 75), (230, 90), (269, 61)])
        page.draw_rect((20, 180, 60, 230))
        page.draw_rect((105, 180, 145, 230))
        page.draw_line((60, 205), (105, 205))
        page.insert_text((300, 225), "CN1")
        page.insert_text((30, 260), "Fig. 1 Wiring")
        page.insert_text((30, 300), "Native text paragraph.")

        record = self.raster(page)
        rows = extract_regions(page, self.root, record, crops=False, overlay=False)
        by_kind = {r["kind"]: r for r in rows}
        self.assertEqual(record["layout"], {"tables": "ok", "vectors": "ok"})
        self.assertEqual(
            set(by_kind), {"table", "diagram", "plot", "label", "caption", "text_block"}
        )
        self.assertEqual(by_kind["table"]["bbox_pt"], [20, 30, 120, 90])
        self.assertEqual(
            (by_kind["table"]["rows_candidate"], by_kind["table"]["columns_candidate"]),
            (2, 2),
        )
        for kind in ("table", "diagram", "plot", "label", "caption"):
            self.assertEqual(by_kind[kind]["evidence_level"], "heuristic")
        self.assertEqual(by_kind["text_block"]["evidence_level"], "pdf_object")
        for region in rows:
            for field in ("doc_id", "page_id", "page_num", "pdf_sha256"):
                self.assertEqual(region[field], record[field])


if __name__ == "__main__":
    unittest.main()
