import json
import unittest

from yearproj.context_builder import ContextBuilder
from yearproj.corpus_loader import Page
from yearproj.retrieval_contract import RankedHit
from yearproj.staged_retrieval import Query


class CorpusSource:
    def __init__(self):
        body = "intro clean filter with water and rinse again"
        self.source = {
            ("MAN-1", 1): Page("MAN-1", 1, body, "p1"),
            ("MAN-1", 2): Page("MAN-1", 2, "with water", "p2"),
            ("MAN-1", 3): Page("MAN-1", 3, "with water", "p3"),
        }

    def evidence_text(self, doc_id, page_num):
        return self.source[doc_id, page_num].text


class CharTokenizer:
    def encode(self, text):
        return list(map(ord, text))


class ContextBuilderTest(unittest.TestCase):
    def setUp(self):
        self.source = CorpusSource()
        self.manifest = {
            "MAN-1": {
                "drive_url": "https://example.com/manual.pdf",
                "sha256": "hash",
                "filename": "manual.pdf",
                "model": "ABC-12",
            },
        }
        self.chunks = [
            self.chunk(1, 0, 29),
            self.chunk(1, 19, len(self.source.evidence_text("MAN-1", 1))),
            self.chunk(1, 6, 14),
            self.chunk(2, 0, 10),
            self.chunk(3, 0, 10),
            {
                **self.chunk(2, 0, 10),
                "kind": "verified_table_row",
                "chunk_id": "table-1-row-2",
                "start_char": None,
                "end_char": None,
                "table_num": 1,
                "table_row": 2,
                "text": "Problem: insufficient pressure\nValue: 1.5 bar",
                "text_source": "visually_transcribed_from_pdf",
            },
        ]
        self.builder = ContextBuilder(
            self.source, self.manifest, self.chunks, corpus_revision="v2"
        )

    def chunk(self, page, start, end):
        key = "MAN-1", page
        return {
            "doc_id": key[0],
            "page_num": page,
            "page_id": self.source.source[key].page_id,
            "chunk_id": f"{page}:{start}-{end}",
            "kind": "page_text",
            "start_char": start,
            "end_char": end,
            "text": self.source.evidence_text(*key)[start:end],
            "text_source": "native",
            "pdf_sha256": "hash",
        }

    def test_overlap_uses_original_text_and_retains_all_intervals(self):
        hit = RankedHit("MAN-1", 1, 0.1)
        result = self.builder.build(Query("clean filter", model="ABC-12"), [hit, hit])
        self.assertEqual(len(result.evidence), 1)
        item = result.evidence[0]
        self.assertEqual(item.source_text, self.source.evidence_text("MAN-1", 1))
        self.assertEqual(
            {source.hit.chunk_id for source in item.sources},
            {chunk["chunk_id"] for chunk in self.chunks[:3]},
        )
        self.assertEqual({source.retrieval_rank for source in item.sources}, {1})
        self.assertEqual(item.sources[0].pdf_filename, "manual.pdf")
        self.assertEqual(item.sources[0].pdf_sha256, "hash")
        self.assertEqual(
            json.loads(result.text)["sources"][0]["pdf_url"],
            self.manifest["MAN-1"]["drive_url"],
        )
        self.assertNotIn("needs_model_confirmation", result.limits)

    def test_deduplicates_text_across_pages_without_losing_table_or_citations(self):
        result = self.builder.build(
            "pressure", [RankedHit("MAN-1", page, 0.0) for page in (2, 3)]
        )
        self.assertEqual(len(result.evidence), 2)
        table, duplicate = result.evidence
        self.assertEqual(
            (table.sources[0].table_num, table.sources[0].table_row), (1, 2)
        )
        self.assertEqual(duplicate.source_text, "with water")
        self.assertEqual([source.hit.page_num for source in duplicate.sources], [2, 3])
        self.assertIn("needs_model_confirmation", result.limits)

    def test_tokenizer_counts_rendered_citations_and_skips_oversized_items(self):
        table = RankedHit.from_corpus_chunk(self.chunks[-1], -10)
        ordinary = RankedHit.from_corpus_chunk(self.chunks[4], 20)
        only = self.builder.build("pressure", [ordinary], tokenizer=CharTokenizer())
        result = self.builder.build(
            "pressure",
            [table, ordinary],
            token_budget=only.token_count,
            tokenizer=CharTokenizer(),
        )
        self.assertEqual(result.text, only.text)
        self.assertEqual(result.token_count, len(result.text))
        self.assertFalse(result.token_count_is_estimate)
        self.assertIn("token_budget_exhausted", result.limits)
        zero = self.builder.build("pressure", [table], token_budget=0, tokenizer=len)
        self.assertEqual((zero.text, zero.token_count, zero.evidence), ("", 0, ()))
        self.assertIn("no_evidence", zero.limits)

    def test_explicit_chunk_is_not_expanded_and_visual_request_is_flagged(self):
        hit = RankedHit.from_corpus_chunk(self.chunks[2], 1)
        result = self.builder.build("Что означают зелёные квадраты на шкале?", [hit])
        self.assertEqual(result.evidence[0].source_text, self.chunks[2]["text"])
        self.assertEqual(result.token_count, len(result.text.encode("utf-8")))
        self.assertIn("visual_check_required", result.limits)
        self.assertRaises(
            ValueError,
            self.builder.build,
            "filter",
            [RankedHit("MAN-1", 1, 1, "wrong")],
        )
        self.assertEqual(self.builder.build(" ", [hit]).evidence, ())


if __name__ == "__main__":
    unittest.main()
