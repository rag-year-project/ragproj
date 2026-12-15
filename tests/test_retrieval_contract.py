"""Контракт документного этапа и экспорта доказательств."""

import unittest
from dataclasses import replace

from test_staged_retrieval import release

from yearproj.retrieval.retrieval_contract import (
    RankedHit,
    evidence_records,
    search_external,
)
from yearproj.retrieval.staged_retrieval import Query, SearchPlan, StagedRetriever


class ScopedRetriever:
    """Внешняя модель для теста областей и агрегации, без реального E5."""

    def __init__(self, hits: tuple[RankedHit, ...], enforce_scope: bool = True):
        self.hits = hits
        self.enforce_scope = enforce_scope
        self.scopes = []

    def search(self, query: Query, *, allowed_docs: frozenset[str], top_k: int) -> tuple[RankedHit, ...]:
        self.scopes.append(allowed_docs)
        return tuple(p for p in self.hits if not self.enforce_scope or p.doc_id in allowed_docs)[:top_k]


class ContractTests(unittest.TestCase):
    """Ранги остаются прежними и могут ограничить внешний алгоритм."""

    def test_document_ranks_equal_to_lexical_stage(self):
        query = Query("промывка", brand="Brand")
        plan = SearchPlan("maxp", "hard", depth=1)
        for family in ("bm25", "tfidf"):
            with self.subTest(family=family):
                engine = StagedRetriever(release(), family=family)
                selected = engine.rank_documents(query, plan)
                ranked = engine.search(query, plan)
                self.assertEqual(selected.manuals, ranked.manuals)
                self.assertEqual(selected.clarification, ranked.clarification)
                self.assertEqual(selected.primary_scope, ranked.effective_page_scope)

    def test_external_fallback_and_scope_validation(self):
        query = Query("промывка", brand="Brand")
        ranking = StagedRetriever(release()).rank_documents(query, SearchPlan("maxp", "hard", depth=1))
        extra = min(ranking.fallback_scopes[0] - ranking.primary_scope)
        hit = RankedHit(extra, 1, 0.25)
        mock = ScopedRetriever((hit,))
        hits, scope = search_external(mock, query, ranking, top_k=5)
        self.assertEqual(hits, (hit,))
        self.assertEqual(mock.scopes, [ranking.primary_scope, scope])
        with self.assertRaises(ValueError):
            search_external(ScopedRetriever((hit,), False), query, ranking, top_k=5)
        empty = ScopedRetriever(())
        self.assertEqual(search_external(empty, Query(" "), ranking, top_k=5)[0], ())
        self.assertEqual(empty.scopes, [])

    def test_evidence_uses_original_and_char_offsets(self):
        engine = StagedRetriever(release())
        hit = RankedHit("MAN-1", 1, -0.2, chunk_id="a", start=0, end=5)
        records = evidence_records(engine, (hit,), {"MAN-1": {"drive_url": "https://example.test/a"}},
                                   method="mock", corpus_revision="v2", chunking={"units": "chars"})
        self.assertEqual(records[0]["source_text"], "помпа")
        self.assertEqual(records[0]["page_id"], "manual_a_p001")
        self.assertEqual(records[0]["corpus_revision"], "v2")
        with self.assertRaises(ValueError):
            evidence_records(engine, (replace(hit, end=100),), {"MAN-1": {}}, method="mock", corpus_revision="v2")

    def test_corpus_rag_table_transcription_has_physical_key_only(self):
        engine = StagedRetriever(release())
        row = {"doc_id": "MAN-1", "page_num": 1, "page_id": "manual_a_p001", "chunk_id": "table-row",
                   "kind": "verified_table_row", "pdf_sha256": "hash", "text": "Mode: 15",
                   "table_num": 2, "table_row": 1, "text_source": "visually_transcribed_from_pdf"}
        hit = RankedHit.from_corpus_chunk(row, 0.5)
        docs = {"MAN-1": {"sha256": "hash"}}
        record, = evidence_records(engine, (hit,), docs, method="mock", corpus_revision="v2",
                                   chunks={"table-row": row})
        self.assertEqual(record["source_text"], row["text"])
        self.assertEqual(record["table_num"], 2)
        self.assertIsNone(record["start_char"])
        with self.assertRaises(ValueError):
            evidence_records(engine, (hit,), docs, method="mock", corpus_revision="v2")
