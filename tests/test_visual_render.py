"""Verify raster geometry, artifact integrity and process scheduling."""

import hashlib
import os
import unittest
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pymupdf

from yearproj.visual.render import parallel_map, render_page

REAL_PDF = (
    Path(__file__).resolve().parents[1]
    / "data/pdf_manuals/MAN-001_Baxi_800_Combi_2.pdf"
)


def _process_id(value: int) -> tuple[int, int]:
    return value, os.getpid()


class VisualRenderTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.output = Path(directory.name)

    def test_cropbox_and_rotation_agree_with_pixels(self) -> None:
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=320, height=240)
            page.set_cropbox(pymupdf.Rect(10, 20, 310, 220))
            page.draw_rect(pymupdf.Rect(30, 40, 70, 60), fill=(1, 0, 0))
            page.set_rotation(90)
            record = render_page(page, self.output, "MAN-1_p001", 144, "png", 90)

        self.assertEqual((record["width_pt"], record["height_pt"]), (200, 300))
        self.assertEqual((record["width_px"], record["height_px"]), (400, 600))
        self.assertEqual(record["rotation"], 90)
        image_path = self.output / record["image_path"]
        pixmap = pymupdf.Pixmap(image_path)
        self.assertEqual(pixmap.pixel(300, 100), (255, 0, 0))
        self.assertEqual(pixmap.pixel(100, 100), (255, 255, 255))
        self.assertEqual(
            record["image_sha256"], hashlib.sha256(image_path.read_bytes()).hexdigest()
        )

    def test_failed_replace_preserves_previous_file(self) -> None:
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=200, height=300)
            record = render_page(page, self.output, "MAN-1_p001", 72, "png", 90)
            image_path = self.output / record["image_path"]
            original = image_path.read_bytes()
            page.draw_rect(pymupdf.Rect(30, 40, 70, 60), fill=(1, 0, 0))
            with (
                patch(
                    "yearproj.visual.render.os.replace",
                    side_effect=OSError("interrupted"),
                ),
                self.assertRaisesRegex(OSError, "interrupted"),
            ):
                render_page(page, self.output, "MAN-1_p001", 72, "png", 90)
            self.assertEqual(image_path.read_bytes(), original)
            self.assertEqual(list(image_path.parent.iterdir()), [image_path])

    def test_bad_settings_fail_before_creating_an_artifact(self) -> None:
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=200, height=300)
            for args in (
                ("../page", 72, "png", 90),
                ("CON", 72, "png", 90),
                ("page", 0, "png", 90),
                ("page", 72, "bmp", 90),
                ("page", 72, "jpeg", 101),
                ("page", 6000, "png", 90),
            ):
                with self.subTest(args=args), self.assertRaises(ValueError):
                    render_page(page, self.output, *args)
        self.assertEqual(list(self.output.iterdir()), [])

    @unittest.skipUnless(REAL_PDF.is_file(), "local corpus PDF is unavailable")
    def test_real_pdf_repeated_raster_has_the_same_hash(self) -> None:
        with pymupdf.open(REAL_PDF) as pdf:
            page = pdf[0]
            for fmt, signature in (
                ("png", b"\x89PNG\r\n\x1a\n"),
                ("jpeg", b"\xff\xd8"),
            ):
                with self.subTest(fmt=fmt):
                    record = render_page(
                        page, self.output, "MAN-1_Baxi_800_Combi_2_p001", 150, fmt, 90
                    )
                    repeat = render_page(
                        page, self.output, "MAN-1_Baxi_800_Combi_2_p001", 150, fmt, 90
                    )
                    path = self.output / record["image_path"]
                    self.assertEqual(record, repeat)
                    self.assertEqual(
                        (record["width_px"], record["height_px"]), (1241, 1754)
                    )
                    self.assertEqual(path.stat().st_size, record["bytes"])
                    self.assertTrue(path.read_bytes().startswith(signature))


class ParallelMapTests(unittest.TestCase):
    def test_single_worker_uses_current_process(self) -> None:
        self.assertEqual(
            list(parallel_map(_process_id, [1, 2], 1)),
            [(1, os.getpid()), (2, os.getpid())],
        )

    def test_spawn_keeps_input_order_and_bounds_read_ahead(self) -> None:
        consumed = []

        def jobs() -> Iterator[int]:
            for job in range(10):
                consumed.append(job)
                yield job

        ordered = parallel_map(_process_id, jobs(), 2)
        first = next(ordered)
        self.assertLessEqual(len(consumed), 3)
        results = [first, *ordered]
        self.assertEqual([job for job, _pid in results], list(range(10)))
        self.assertTrue(all(pid != os.getpid() for _job, pid in results))
