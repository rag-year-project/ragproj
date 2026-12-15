"""Контракт двухэтапного поиска и проверка происхождения физических страниц."""

import hashlib
import inspect
import unittest
from dataclasses import replace

from yearproj.corpus.corpus_loader import Corpus, Document, Page, ValidationReport
from yearproj.retrieval.lexical_retrieval import BM25Retriever, SearchResult
from yearproj.retrieval.retrieval_v3_data import Release, check_expansions
from yearproj.retrieval.staged_retrieval import (
    Query,
    SearchPlan,
    StagedRetriever,
    aggregate_pages,
    category_key,
    content_query,
    extract_query,
    rrf,
)


def release() -> Release:
    """Создать исходные страницы, неполный профиль и разные статусы применимости."""
    pages = (
        Page("MAN-1", 1, "помпа промывка кофейный", "manual_a_p001"),
        Page("MAN-1", 2, "прочие части", "manual_a_p002"),
        Page("MAN-2", 1, "помпа промывка", "manual_b_p001"),
        Page("MAN-3", 1, "шум компрессор", "manual_c_p001"),
    )
    documents = {doc: Document(doc, count)
                 for doc, count in (("MAN-1", 2), ("MAN-2", 1), ("MAN-3", 1))}
    corpus = Corpus(documents, pages, ValidationReport(diagnostic=False))
    profiles = {
        "MAN-1": {"brand": "Brand", "category": "Кофемашина", "eligible_for_index": True,
                  "profile_text": "помпа промывка"},
        "MAN-2": {"brand": "Brand", "category": "Кофемашина", "eligible_for_index": True,
                  "profile_text": ""},
        "MAN-3": {"brand": "Other", "category": "Холодильник", "eligible_for_index": False,
                  "profile_text": "компрессор"},
    }
    entries = [{"doc_id": doc, "status": "documented_scope"} for doc in ("MAN-1", "MAN-2")]
    model_keys = {"abc1": entries, "abc2": entries[:1],
                  "abc3": [{"doc_id": "MAN-2", "status": "catalogue_only"}]}
    matrix = ({
        "doc_id": "MAN-1",
        "observations": [
            {"label": "промывка", "scope": "unknown", "presence": "present",
             "evidence": {"status": "visually_checked_pdf"}},
            {"label": "помпа", "scope": "series", "presence": "unknown"},
        ],
    },)
    applicability = ({"doc_id": "MAN-2", "label": "помпа", "scope": "series",
                      "presence": "present", "evidence": {"status": "visually_checked_pdf"}},)
    relation = ({"doc_ids": ["MAN-1", "MAN-2"], "kind": "related_manuals"},)
    return Release(corpus, corpus, profiles, model_keys, {}, matrix, applicability, relation, (), {})


class StagedRetrievalTests(unittest.TestCase):
    """Проверить границы индексов, согласованность рангов и безопасный fallback."""

    def setUp(self) -> None:
        """Подготовить общий тестовый выпуск для обоих лексических семейств."""
        self.data = release()

    def test_legacy_control_matches_unchanged_bm25(self) -> None:
        """R00 сохраняет ранги, оценки и формальный нулевой хвост старого поиска."""
        baseline = BM25Retriever(self.data.original.pages)
        engine = StagedRetriever(self.data)
        plan = SearchPlan("maxp", "flat", limit_eligible=False, restrict_context=False, legacy=True)
        result = engine.search(Query("помпа"), plan)
        self.assertEqual(list(result.pages), baseline.search("помпа", top_k=100))

    def test_no_padding_in_either_family(self) -> None:
        """Страницы без общего токена исключаются при любом K."""
        for family in ("bm25", "tfidf"):
            with self.subTest(family=family):
                engine = StagedRetriever(self.data, family=family)
                result = engine.search(Query("помпа"))
                self.assertEqual({(hit.doc_id, hit.page_num) for hit in result.pages},
                                 {("MAN-1", 1), ("MAN-2", 1)})
                self.assertFalse(engine.search(Query("несуществующий")).pages)

    def test_ineligible_and_missing_profile(self) -> None:
        """Отключённый профиль отсутствует, пустой восстанавливается по страницам."""
        engine = StagedRetriever(self.data)
        result = engine.search(Query("помпа"), SearchPlan("profile", "flat"))
        self.assertEqual({hit.doc_id for hit in result.manuals}, {"MAN-1", "MAN-2"})
        self.assertNotIn(("MAN-3", 1), engine._manuals["profile"].terms)
        control = engine.search(Query("компрессор"), SearchPlan("maxp", "flat", limit_eligible=False))
        self.assertEqual(control.pages[0].doc_id, "MAN-3")
        self.assertFalse(engine.search(Query("компрессор")).pages)

    def test_feature_weights_ignore_unproven_scope(self) -> None:
        """Только визуально проверенное наличие с областью даёт положительный вклад."""
        engine = StagedRetriever(self.data)
        plan = SearchPlan("profile", "flat", matrix="simple")
        result = engine.search(Query("помпа промывка"), plan)
        features = {hit.doc_id: hit.features for hit in result.manuals}
        self.assertEqual(features, {"MAN-1": (), "MAN-2": ("помпа",)})

    def test_different_models_and_safe_ambiguity(self) -> None:
        """Совпадающий ключ сохраняет несколько вариантов, каталог требует уточнения."""
        engine = StagedRetriever(self.data)
        hard = SearchPlan("maxp", "hard")
        shared = engine.search(Query("помпа", model="ABC-1"), hard)
        self.assertEqual(shared.exact_candidates, ("MAN-1", "MAN-2"))
        self.assertEqual(shared.model_status, "multiple")
        self.assertTrue(shared.clarification)
        self.assertEqual(shared.related_candidates, ("MAN-1", "MAN-2"))
        exact = engine.search(Query("помпа", model="ABC-2"), hard)
        self.assertEqual({p.doc_id for p in exact.pages}, {"MAN-1"})
        self.assertFalse(exact.clarification)
        uncertain = engine.search(Query("помпа", model="ABC-3"), hard)
        self.assertEqual(uncertain.model_status, "catalogue_or_conflict")
        self.assertEqual(len(uncertain.pages), 2)
        self.assertTrue(uncertain.clarification)

    def test_global_fallback(self) -> None:
        """Пустой фильтр бренда или отсутствие совпадений внутри top-1 включает fallback."""
        engine = StagedRetriever(self.data)
        hard = SearchPlan("profile", "hard", depth=1, limit_eligible=False)
        result = engine.search(Query("прочие части", brand="unknown"), hard)
        self.assertTrue(result.fallback)
        self.assertEqual((result.pages[0].doc_id, result.pages[0].page_num), ("MAN-1", 2))
        miss = engine.search(Query("шум"), SearchPlan("profile", "hard", depth=1))
        self.assertTrue(miss.fallback)

    def test_rank_fusion_and_aggregation(self) -> None:
        """Проверить ручной расчёт MaxP, среднего Top-N и двух вкладов RRF."""
        hits = [SearchResult("MAN-2", 1, None, "", 5, 1), SearchResult("MAN-1", 1, None, "", 4, 2),
                SearchResult("MAN-1", 2, None, "", 2, 3)]
        self.assertEqual(aggregate_pages(hits, 1), {"MAN-2": 5, "MAN-1": 4})
        self.assertEqual(aggregate_pages(hits, 3), {"MAN-2": 5, "MAN-1": 3})
        self.assertAlmostEqual(rrf([(["a", "b", "a"], 1), (["b"], 0.5)])["b"],
                               1 / 12 + 0.5 / 11)

    def test_query_contract_and_marker_preservation(self) -> None:
        """Публичный запрос не содержит Gold, удаление маркеров сохраняет коды."""
        self.assertEqual(list(inspect.signature(Query).parameters), ["text", "brand", "category", "model"])
        self.assertEqual(category_key("Встраиваемый духовой шкаф"), category_key("духовой шкаф"))
        self.assertEqual(content_query("Bosch: духовка не греет СВЧ E15", "Bosch", "духовой шкаф"),
                         ": не греет СВЧ E15")

    def test_extract_literal_user_context(self) -> None:
        """Контекст извлекается только из явно названных пользователем маркеров."""
        query = extract_query("Кофемашина Brand, почему шумит помпа?", self.data)
        self.assertEqual((query.brand, query.category), ("Brand", "Кофемашина"))
        self.assertEqual(query.model, "")
        self.assertIn("шумит помпа", query.text)

    def test_e7_boundary_and_evidence(self) -> None:
        """Расширение E7 не должно изменять исходный текст или подменять цитату."""
        page = self.data.original.pages[0]
        append = " synthetic"
        changed = Page(page.doc_id, page.page_num, page.text + append, page.page_id)
        expanded = Corpus(self.data.original.documents, (changed, *self.data.original.pages[1:]), self.data.original.report)
        row = {"doc_id": page.doc_id, "page_num": page.page_num, "page_id": page.page_id,
               "original_text_end": len(page.text), "original_sha256": hashlib.sha256(page.text.encode()).hexdigest(),
               "added_char_count": len(append)}
        check_expansions(self.data.original, expanded, [row])
        engine = StagedRetriever(replace(self.data, expanded=expanded), expanded=True)
        result = engine.search(Query("synthetic"))
        self.assertEqual(result.pages[0].text, page.text)
        with self.assertRaises(ValueError):
            check_expansions(self.data.original, expanded, [{**row, "original_text_end": 1}])


if __name__ == "__main__":
    unittest.main()
