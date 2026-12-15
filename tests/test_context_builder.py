import json
import unittest

from yearproj.context.context_builder import ContextBuilder
from yearproj.corpus.corpus_loader import Page
from yearproj.retrieval.retrieval_contract import RankedHit
from yearproj.retrieval.staged_retrieval import Query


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

    def test_scoped_citations_attributed_only_to_original_chunk(self):
        for citation_format in ("expanded", "compact"):
            with self.subTest(citation_format=citation_format):
                result = self.builder.build(
                    "clean filter",
                    [RankedHit("MAN-1", 1, 1)],
                    citation_format=citation_format,
                    reference_scope="request1",
                )
                body = json.loads(result.text)
                citations = result.citations()
                labels = [
                    source[0] if citation_format == "compact" else source["citation_id"]
                    for source in body["sources"]
                ]
                self.assertEqual(labels, list(citations))
                self.assertEqual(list(body["source_spans"]), labels)
                for label, source in citations.items():
                    start, end = body["source_spans"][label]
                    self.assertEqual(source.context_span, (start, end))
                    self.assertEqual(source.source_text, body["source_text"][start:end])
                    self.assertEqual(
                        source.source_text,
                        self.source.evidence_text(*source.hit.key)[
                            source.hit.start : source.hit.end
                        ],
                    )
                    self.assertNotEqual(source.source_text, body["source_text"])
                next_result = self.builder.build(
                    "clean filter",
                    [RankedHit("MAN-1", 1, 1)],
                    citation_format=citation_format,
                    reference_scope="request2",
                )
                self.assertFalse(set(citations) & set(next_result.citations()))

    def test_cross_pdf_duplicates_retain_own_source_and_exact_table_row(self):
        self.source.source["MAN-2", 1] = Page("MAN-2", 1, "with water", "other-p1")
        chunks = [
            *self.chunks,
            {
                **self.chunks[3],
                "doc_id": "MAN-2",
                "page_num": 1,
                "page_id": "other-p1",
                "chunk_id": "other-chunk",
                "pdf_sha256": "other-hash",
            },
        ]
        manifest = {
            **self.manifest,
            "MAN-2": {
                "drive_url": "https://example.com/other.pdf",
                "sha256": "other-hash",
                "filename": "other.pdf",
                "model": "OTHER-1",
            },
        }
        builder = ContextBuilder(self.source, manifest, chunks, corpus_revision="v2")
        result = builder.build(
            Query("pressure", model="ABC-12"),
            [RankedHit("MAN-1", 2, 1), RankedHit("MAN-2", 1, 0)],
            citation_format="compact",
        )
        self.assertIn("needs_model_confirmation", result.limits)
        self.assertEqual(len(result.evidence), 2)
        table, duplicate = result.evidence
        row = result.citations()["E1.1"]
        self.assertEqual(row.source_text, table.source_text)
        self.assertEqual(row.text_source, "visually_transcribed_from_pdf")
        self.assertIsNone(row.hit.start)
        self.assertEqual((row.table_num, row.table_row), (1, 2))
        self.assertEqual(
            [s.pdf_sha256 for s in duplicate.sources], ["hash", "other-hash"]
        )
        for label, expected_hash in [("E2.1", "hash"), ("E2.2", "other-hash")]:
            source = result.citations()[label]
            self.assertEqual(source.source_text, "with water")
            self.assertEqual(source.pdf_sha256, expected_hash)
        self.assertNotIn("source_spans", json.loads(result.text.splitlines()[1]))

    def test_compact_budget_counts_metadata_and_empty_result_has_no_ids(self):
        hit = RankedHit.from_corpus_chunk(self.chunks[4], 1)
        args = {
            "citation_format": "compact",
            "reference_scope": "request1",
            "tokenizer": len,
        }
        result = self.builder.build("water", [hit], **args)
        cost = len(result.text)
        self.assertEqual(result.token_count, cost)
        self.assertIn("request1:E1.1", result.citations())
        exact_fit = self.builder.build("water", [hit], token_budget=cost, **args)
        self.assertEqual(exact_fit.text, result.text)
        self.assertEqual(exact_fit.citations(), result.citations())
        empty = self.builder.build("water", [hit], token_budget=cost - 1, **args)
        self.assertEqual(empty.citations(), {})
        self.assertIn("token_budget_exhausted", empty.limits)
        self.assertIn("no_evidence", empty.limits)

    def test_context_strategies_respect_budget_and_preserve_scope(self):
        hits = [RankedHit("MAN-1", page, 0.0) for page in (1, 2, 3)]
        results = {
            strategy: self.builder.build(
                "pressure",
                hits,
                citation_format="compact",
                strategy=strategy,
                token_budget=290,
            )
            for strategy in ("C1", "C2", "C3", "C4")
        }
        self.assertEqual(
            next(iter(results["C1"].citations().values())).hit.kind,
            "verified_table_row",
        )
        self.assertEqual(next(iter(results["C2"].citations().values())).hit.page_num, 1)
        for result in results.values():
            self.assertLessEqual(result.token_count, result.token_budget)
            self.assertTrue(result.citations())
            self.assertTrue(
                all(
                    source.hit.doc_id == "MAN-1"
                    for source in result.citations().values()
                )
            )

    def test_diversity_and_neighbors_change_selection_without_adding_pages(self):
        def source_count(text):
            return sum(len(json.loads(line)["sources"]) for line in text.splitlines())

        hits = [RankedHit("MAN-1", 1, 1), RankedHit("MAN-1", 3, 0)]
        sources = {
            strategy: self.builder.build(
                "filter",
                hits,
                tokenizer=source_count,
                token_budget=2,
                strategy=strategy,
            )
            .citations()
            .values()
            for strategy in ("C1", "C3", "C4")
        }
        self.assertEqual([s.hit.page_num for s in sources["C1"]], [1, 1])
        self.assertEqual([s.hit.page_num for s in sources["C3"]], [1, 3])
        self.assertEqual([s.hit.start for s in sources["C1"]], [0, 19])
        self.assertEqual([s.hit.start for s in sources["C4"]], [0, 6])

    def test_invalid_format_strategy_and_scope(self):
        for args in (
            {"citation_format": "mystery"},
            {"strategy": "C5"},
            {"reference_scope": "a:b"},
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.builder.build("filter", [], **args)


if __name__ == "__main__":
    unittest.main()
