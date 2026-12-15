import unittest

from yearproj.corpus_v2 import clean, corruption, severe
from yearproj.corpus_v2_eval import anchor_present, normalize, words_in_region


class CorpusV2Tests(unittest.TestCase):
    def test_detects_mixed_corruption_separately_from_codes(self):
        broken = "1нстр.ц01 ср18ст+о 5р18+(р3т106но 80я 'онт17н1р 3с5о06Cо+(н31 н(A3н(1тс0я их исправление"
        readable = (
            "Используйте устройство ECAM220.60.B и проверьте коды A16 B4 D2 и E09."
        )
        self.assertTrue(severe(broken, corruption(broken)))
        self.assertFalse(severe(readable, corruption(readable)))

    def test_cleanup_respects_witnesses_and_paragraphs(self):
        self.assertEqual(
            clean("предупреже-\nние\n\nкабель-\nканал \x07A16", {"предупрежение"}),
            "предупрежение\n\nкабель-\nканал  A16",
        )

    def test_projection_and_literal_tokens(self):
        tsv = (
            "level\tblock_num\tpar_num\tline_num\tleft\ttop\twidth\theight\ttext\n"
            "5\t1\t1\t1\t20\t20\t10\t10\tA16\n5\t1\t1\t1\t80\t20\t10\t10\tA160\n"
        )
        self.assertEqual(words_in_region(tsv, (100, 100), (0, 0, 0.5, 0.5)), "A16")
        self.assertFalse(anchor_present("A16", "A160"))
        self.assertEqual(normalize("a b"), normalize("a\nb"))


if __name__ == "__main__":
    unittest.main()
