"""Проверки математических свойств и жизненного цикла TF-IDF.

Оценки сверяются с ручным вычислением на малом корпусе. Отдельно
проверяем униграммы, хранение CSR и повторное использование
обученного векторизатора. Общий API проверяет test_lexical_contract.
"""

import math
import unittest
from unittest.mock import patch

from sklearn.feature_extraction.text import TfidfVectorizer

from yearproj.corpus.corpus_loader import Page
from yearproj.retrieval.lexical_retrieval import LexicalRetriever
from yearproj.retrieval.tfidf_retrieval import TfidfRetriever


class TfidfRetrieverTest(unittest.TestCase):
    """Численные и технические проверки модели TF-IDF.

    Attributes:
        pages: Три индексируемые страницы и одна страница без токенов.
    """

    def setUp(self) -> None:
        """Подготовить страницы с разными TF и DF для токенов a и b."""
        self.pages = [
            Page("MAN-1", 1, "a a b"),
            Page("MAN-1", 2, "b"),
            Page("MAN-2", 1, "c"),
            Page("MAN-2", 2, "..."),
        ]

    def test_cosine_matches_manual_tfidf(self) -> None:
        """Косинусы для запроса «a b» совпадают с ручным расчётом.

        Страница «a a b» проверяет линейную TF, «b» — другой DF,
        «c» — нулевую близость. Пунктуационная страница не входит в N.
        """
        retriever = TfidfRetriever(self.pages)
        scores = {
            (hit.doc_id, hit.page_num): hit.score
            for hit in retriever.search("a b")
        }

        # N=3, df(a)=1, df(b)=2. Считаем скалярное произведение
        # ненормированных векторов и делим на произведение их L2-норм.
        a_idf = 1 + math.log(4 / 2)
        b_idf = 1 + math.log(4 / 3)
        query_norm = math.hypot(a_idf, b_idf)
        first_norm = math.hypot(2 * a_idf, b_idf)
        first_score = (2 * a_idf**2 + b_idf**2) / (first_norm * query_norm)
        self.assertAlmostEqual(scores[("MAN-1", 1)], first_score, places=12)
        self.assertAlmostEqual(
            scores[("MAN-1", 2)], b_idf / query_norm, places=12
        )
        self.assertEqual(scores[("MAN-2", 1)], 0.0)
        self.assertEqual(len(scores), 3)

    def test_same_normalized_vector_has_cosine_one(self) -> None:
        """Запрос с повтором «a a b» совпадает с вектором страницы.

        Ожидается косинус 1. Это выявляет отброшенную частоту в запросе
        или пропуск нормализации хотя бы одного вектора.
        """
        first = TfidfRetriever(self.pages).search("a a b")[0]
        self.assertEqual((first.doc_id, first.page_num), ("MAN-1", 1))
        self.assertAlmostEqual(first.score, 1.0, places=12)

    def test_vectorizer_uses_common_tokens_and_unigrams(self) -> None:
        """Коды, составной термин и однобуквенный токен входят в словарь.

        Словарь из одной страницы точно повторяет уникальные токены,
        заданные общим правилом. Так проверяем отсутствие второго
        шаблона sklearn, который мог бы отбросить f и x.
        """
        retriever = TfidfRetriever(
            [Page("MAN-1", 1, "F.49 F49 насос-фильтр x")]
        )
        self.assertEqual(
            set(retriever._vectorizer.vocabulary_),
            {"f", "49", "f49", "насос", "фильтр", "x"},
        )
        self.assertAlmostEqual(
            retriever.search("F.49 F49 насос-фильтр x")[0].score,
            1.0,
            places=12,
        )

    def test_fits_once_and_keeps_csr_after_queries(self) -> None:
        """Глобальные и локальные запросы читают один обученный CSR.

        Перехват fit_transform выявляет повторное обучение. Проверяем
        трёхстрочную разреженную матрицу до и после запросов.
        """
        with patch.object(
            TfidfVectorizer,
            "fit_transform",
            autospec=True,
            side_effect=TfidfVectorizer.fit_transform,
        ) as fit:
            retriever = TfidfRetriever(self.pages)
            matrix = retriever._matrix
            self.assertEqual(matrix.format, "csr")
            self.assertEqual(matrix.shape, (3, 3))

            # Фильтр и запросы меняют только используемые строки.
            searcher: LexicalRetriever = retriever
            self.assertTrue(searcher.search("a b"))
            self.assertTrue(searcher.search("a b", doc_id="MAN-1"))
            self.assertEqual(searcher.search("a", doc_id="MAN-2"), [])
            self.assertIs(retriever._matrix, matrix)
        fit.assert_called_once()


if __name__ == "__main__":
    unittest.main()
