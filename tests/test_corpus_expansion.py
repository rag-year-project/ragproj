import unittest

from yearproj.corpus.corpus_expansion import expanded_rows, validate_rows
from yearproj.corpus.semantic_expansion import Limits


class TestCorpusExpansion(unittest.TestCase):
    def test_preserves_schema_protected_pages_and_original_text(self):
        originals = [
            {
                "doc_id": doc,
                "page_id": page_id,
                "page_num": n,
                "image_path": f"{page_id}.png",
                "text": "Brewing unit. B4, 3–5 с, ≤ 150 мл.\r\n",
                "char_count": 37,
            }
            for doc, page_id, n in (
                ("MAN-62", "a", 1),
                ("MAN-62", "b", 2),
                ("MAN-19", "c", 1),
            )
        ]
        candidate = {
            "kind": "bilingual",
            "concept_id": "brew_unit",
            "text": "заварочный блок",
            "matched_text": "Brewing unit",
            "source_span": [0, 12],
        }
        diagnostics = {
            "a": {"language": "en", "indexable_after": True},
            "b": {"language": "en", "indexable_after": False},
            "c": {"language": "en", "indexable_after": True},
        }
        evidence = {
            "pages": originals,
            "candidates": {key: {"bilingual": [candidate]} for key in diagnostics},
            "categories": {"MAN-62": "Кофемашина"},
            "diagnostics": diagnostics,
            "rejected": {},
        }
        pairs = list(expanded_rows(evidence, ["bilingual"], Limits(max_ratio=1)))
        pages = [page for page, _ in pairs]
        traces = [trace for _, trace in pairs if trace]
        self.assertEqual(len(traces), 1)
        self.assertEqual(pages[0]["text"], originals[0]["text"] + "\n\nзаварочный блок")
        self.assertEqual(pages[1:], originals[1:])
        validate_rows(originals, pages, traces, diagnostics)
        pages[0] = {**pages[0], "char_count": 38}
        with self.assertRaisesRegex(ValueError, "Incompatible row"):
            validate_rows(originals, pages, traces, diagnostics)
