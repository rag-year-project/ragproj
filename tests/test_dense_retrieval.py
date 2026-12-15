"""Проверить dense-индекс, обе модели и маршруты без весов и сети."""

import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from test_staged_retrieval import release

from yearproj.corpus.corpus_loader import Page
from yearproj.evaluation.evaluation_pipeline import (
    EvidenceGroup,
    GoldQuestion,
    PageJudgment,
    RankedRun,
    evaluate,
)
from yearproj.retrieval.dense_encoder import BGE_M3, E5, EncoderSpec, SentenceEncoder
from yearproj.retrieval.dense_mlp import pair_features
from yearproj.retrieval.dense_pipeline import (
    diagnostic_oracle,
    eligible_pages,
    retrieve,
)
from yearproj.retrieval.dense_retrieval import DenseRetriever, EmbeddingIndex
from yearproj.retrieval.retrieval_contract import evidence_records
from yearproj.retrieval.staged_retrieval import Query, SearchPlan, StagedRetriever

SPEC = EncoderSpec("mock", "revision-fixture", 2, 512)


class DenseTests(unittest.TestCase):
    """Проверить векторы, физические ключи и независимость поискового алгоритма от модели."""

    def setUp(self) -> None:
        """Подготовить намеренно неупорядоченные MAN и векторы с общей ничьей."""
        self.pages = (Page("MAN-10", 1, "текст 10", "id-10"),
                      Page("MAN-2", 2, "текст 2:2", "id-2-2"),
                      Page("MAN-2", 1, "текст 2:1", "id-2-1"),
                      Page("MAN-1", 1, "текст 1", "id-1"))
        self.keys = {(p.doc_id, p.page_num): p for p in self.pages}
        self.vectors = np.array([[12, 0], [2, 0], [1, 0], [-1, 1]], dtype=np.float32)
        self.docs = frozenset(p.doc_id for p in self.pages)
        self.encoder = Mock(spec=["spec", "encode_query"])
        self.encoder.spec = SPEC
        self.encoder.encode_query.return_value = np.array([4, 0], dtype=np.float32)
        self.root = TemporaryDirectory()
        self.addCleanup(self.root.cleanup)
        self.path = Path(self.root.name) / "index.npz"

    def write_index(self, **overrides) -> None:
        """Сохранить тестовый NPZ с возможностью заменить повреждённое поле."""
        metadata = {"doc_ids": np.array([p.doc_id for p in self.pages]),
                    "page_nums": np.array([p.page_num for p in self.pages]), "embeddings": self.vectors,
                    "model_id": SPEC.model_id, "revision": SPEC.revision, "max_tokens": SPEC.max_tokens,
                    "passage_prefix": "", "corpus_sha256": "snapshot"}
        np.savez(self.path, **(metadata | overrides))

    def load(self) -> EmbeddingIndex:
        """Открыть архив по допустимым страницам и контрольной сумме корпуса."""
        return EmbeddingIndex.load(self.path, SPEC, self.keys, eligible=frozenset(self.keys),
                                   corpus_sha256="snapshot")

    def retriever(self) -> DenseRetriever:
        """Создать игровой ретривер без файлов и загрузки модели."""
        return DenseRetriever(EmbeddingIndex(SPEC, self.pages, self.vectors, known_docs=self.docs),
                              self.encoder)

    def test_index_and_cosine_top_k(self) -> None:
        """Совпадения сортируются по числовым MAN и странице, cosine нормирован."""
        self.write_index()
        dense = DenseRetriever(self.load(), self.encoder)
        hits = dense.search_pages("pump E15", top_k=9)
        self.assertEqual([(hit.doc_id, hit.page_num) for hit in hits],
                         [("MAN-2", 1), ("MAN-2", 2), ("MAN-10", 1), ("MAN-1", 1)])
        self.assertEqual([hit.rank for hit in hits], [1, 2, 3, 4])
        self.assertEqual(hits[0].text, "текст 2:1")
        self.assertAlmostEqual(hits[0].score, 1)
        self.assertAlmostEqual(hits[-1].score, -(2 ** -0.5), places=6)
        self.assertEqual(dense.search_pages("pump E15", top_k=2), hits[:2])

    def test_filters_and_empty_cases(self) -> None:
        """Пустые области не обращаются к энкодеру, фильтры можно пересечь."""
        dense = self.retriever()
        self.assertEqual(dense.search_pages(" "), [])
        self.assertEqual(dense.search_pages("x", allowed_docs=frozenset()), [])
        self.encoder.encode_query.assert_not_called()
        allowed = frozenset({"MAN-1", "MAN-2"})
        self.assertEqual({r.doc_id for r in dense.search_pages("x", allowed_docs=allowed)}, allowed)
        self.assertEqual({r.doc_id for r in dense.search_pages("x", doc_id="MAN-2")}, {"MAN-2"})
        self.assertEqual(dense.search_pages("x", doc_id="MAN-10", allowed_docs=allowed), [])
        for parameters in ({"top_k": 0}, {"top_k": True}, {"doc_id": "MAN-3"},
                           {"allowed_docs": frozenset({"MAN-100"})}):
            with self.subTest(parameters=parameters), self.assertRaises(ValueError):
                dense.search_pages(" ", **parameters)

    def test_incompatible_archive_metadata_and_encoder(self) -> None:
        """Чужой корпус, модель, ревизия и префикс отклоняются."""
        for field in ("model_id", "revision", "corpus_sha256", "passage_prefix"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.write_index(**{field: "different"})
                self.load()
        self.write_index()
        self.encoder.spec = replace(SPEC, revision="other")
        with self.assertRaises(ValueError):
            DenseRetriever(self.load(), self.encoder)

    def test_legacy_archive_requires_pinned_e5_identity(self) -> None:
        """NPZ без метаданных не принимается как пользовательский неизвестный индекс."""
        np.savez(self.path, doc_ids=np.array([p.doc_id for p in self.pages]),
                 page_nums=np.array([p.page_num for p in self.pages]), embeddings=self.vectors)
        with self.assertRaisesRegex(ValueError, "Неизвестный исторический"):
            self.load()

    def test_bad_keys_and_vectors(self) -> None:
        """Повторы и страницы вне канона, неверная форма и нулевые строки отклоняются."""
        for fields in ({"page_nums": [1, 1, 1, 1]}, {"page_nums": [9, 2, 1, 1]},
                       {"page_nums": [1.0, 2.0, 1.0, 1.0]},
                       {"embeddings": np.ones((4, 3))}, {"embeddings": np.zeros((4, 2))},
                       {"embeddings": np.full((4, 2), np.nan)}):
            with self.subTest(fields=fields.keys()), self.assertRaises(ValueError):
                self.write_index(**fields)
                self.load()
        dense = self.retriever()
        for query in ([0, 0], [1, np.inf], [1, 0, 0], [[1, 0]]):
            with self.subTest(query=query), self.assertRaises(ValueError):
                self.encoder.encode_query.return_value = np.array(query)
                dense.search_pages("x")

    def test_two_model_adapters_use_one_ranker(self) -> None:
        """Проверить ленивую загрузку, префиксы обеих моделей и форму выхода."""
        for spec, prefix in ((E5, "query: "), (BGE_M3, "")):
            with self.subTest(spec=spec.model_id):
                model = Mock(max_seq_length=spec.max_tokens)
                model.get_sentence_embedding_dimension.return_value = spec.dimension
                model.encode.return_value = np.ones((1, spec.dimension), dtype=np.float32)
                factory = Mock(return_value=model)
                with patch.dict("sys.modules", {"sentence_transformers": SimpleNamespace(
                    SentenceTransformer=factory,
                )}):
                    adapter = SentenceEncoder(spec, offline=True)
                    factory.assert_not_called()
                    pages = EmbeddingIndex(spec, self.pages[:1], np.ones((1, spec.dimension)),
                                           known_docs=self.docs)
                    self.assertEqual(DenseRetriever(pages, adapter).search_pages("  E15 ")[0].doc_id, "MAN-10")
                    adapter.encode_passages(["  E15 "], batch_size=1)
                    factory.assert_called_once()
                    self.assertEqual(factory.call_args.kwargs["revision"], spec.revision)
                    self.assertFalse(factory.call_args.kwargs["trust_remote_code"])
                    calls = model.encode.call_args_list
                    self.assertEqual(calls[0].args[0], [prefix + "E15"])
                    self.assertEqual(calls[1].args[0], [spec.passage_prefix + "E15"])

    def test_routing_evaluator_and_evidence(self) -> None:
        """В routed этап передаётся исходный запрос, а Oracle вызывается явно."""
        lexical = StagedRetriever(release())
        pages = tuple(lexical.source.values())
        index = EmbeddingIndex(SPEC, pages, np.array([[1, 0], [0, 1], [1, 0], [-1, 0]]),
                               known_docs=frozenset(p.doc_id for p in pages))
        dense = DenseRetriever(index, self.encoder)
        query = Query("Brand помпа E15", brand="Brand")
        plan = SearchPlan(first="maxp", mode="hard", depth=1)
        run = retrieve(dense, query, mode="routed-bm25", top_k=2, lexical=lexical, plan=plan)
        self.encoder.encode_query.assert_called_with(query.text)
        self.assertTrue(run.hits)
        self.assertEqual({hit.doc_id for hit in run.hits}, run.effective_scope)
        first = run.hits[0].key
        report = evaluate([RankedRun("test", run.hits, run.manuals, run.effective_scope)],
                          [GoldQuestion("test", (PageJudgment(first, 3, "confirmed"),),
                                        (EvidenceGroup("answer", (frozenset({first}),), True),))])
        self.assertEqual(report["summary"]["complete_evidence_10"], 1)
        manifest = {doc: {} for doc in index.corpus.document_ids}
        proof = evidence_records(lexical, run.hits[:1], manifest, method="mock", corpus_revision="v2")
        self.assertEqual(proof[0]["source_text"], lexical.source[first].text)
        global_run = retrieve(dense, query, mode="global", top_k=4)
        maxp_run = retrieve(dense, query, mode="semantic-maxp", top_k=4)
        self.assertEqual(global_run.manuals, maxp_run.manuals)
        self.assertEqual(diagnostic_oracle(dense, query, gold_docs=frozenset({"MAN-3"}),
                                          top_k=4).hits[0].doc_id, "MAN-3")
        with self.assertRaises(ValueError):
            retrieve(dense, query, mode="oracle", top_k=1)

    def test_corpus_scope_excludes_table_only_rows(self) -> None:
        """Набор физически индексируется по page_text, а дубли его чанков схлопываются."""
        corpus = release().original
        page, other = corpus.pages[:2]
        first = {"doc_id": page.doc_id, "page_num": page.page_num, "page_id": page.page_id, "kind": "page_text",
                 "text": page.text, "start_char": 0, "end_char": len(page.text)}
        table = {"doc_id": other.doc_id, "page_num": other.page_num,
                 "page_id": other.page_id, "kind": "verified_table_row"}
        self.path.write_text("".join(json.dumps(row) + "\n" for row in (first, first, table)))
        self.assertEqual(eligible_pages(corpus, self.path), (page,))
        self.path.write_text(json.dumps({**first, "page_id": "wrong"}) + "\n")
        with self.assertRaises(ValueError):
            eligible_pages(corpus, self.path)

    def test_mlp_uses_explicit_training_pairs_only(self) -> None:
        """Подтверждённые +/− включены, страница с неизвестной меткой исключена."""
        labels = [("q", PageJudgment(key, grade, status)) for key, grade, status in (
            (("MAN-1", 1), 3, "confirmed"), (("MAN-1", 2), 0, "confirmed"),
            (("MAN-2", 1), None, "unknown"), (("MAN-2", 2), 1, "confirmed"),
        )]
        queries = {"q": np.array([1, 0])}
        pages = {("MAN-1", 1): np.array([1, 0]), ("MAN-1", 2): np.array([0, 1])}
        x, y = pair_features(queries, pages, labels)
        self.assertEqual(x.shape, (2, 4))
        np.testing.assert_array_equal(y, [1, 0])


if __name__ == "__main__":
    unittest.main()
