import unittest

from yearproj.corpus_context import (
    catalog_key,
    encode_grid,
    grid_is_usable,
    text_in_cell,
)


class CorpusContextTests(unittest.TestCase):
    def test_cells_respect_geometry_and_reading_order(self):
        words = [(8, 3, 5, "world", 92), (2, 3, 5, "hello", 98), (12, 4, 5, "out", 95)]
        self.assertEqual(text_in_cell(words, (0, 0, 10, 10)), "hello world")

    def test_vertical_span_uses_original_cell_address(self):
        bounds = [
            [(0, 0, 10, 10), (10, 0, 20, 10)],
            [(0, 10, 10, 30), (10, 10, 20, 20)],
            [None, (10, 20, 20, 30)],
        ]
        rows = [["Problem", "Cause"], ["A", "B"], [None, "C"]]
        self.assertEqual(
            encode_grid(rows, bounds, (20, 30, 20, 30), resolve_spans=True)[2][0],
            {"span_origin": [1, 0]},
        )
        self.assertIsNone(encode_grid(rows, bounds, (20, 30, 20, 30))[2][0])

    def test_preserve_letter_script_in_catalog(self):
        self.assertEqual(catalog_key("ECAM 220.60.B"), "ecam22060b")
        self.assertNotEqual(catalog_key("B4"), catalog_key("В4"))
        self.assertFalse(grid_is_usable([["1", "2"], ["3", "4"], ["5", "6"]]))


if __name__ == "__main__":
    unittest.main()
