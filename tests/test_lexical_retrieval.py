"""Тесты лексического поиска на небольших синтетических страницах.

Проверяем токенизацию и свойства BM25Okapi: точность оценок,
знак IDF и повторное использование индекса. Общие для поисковиков
сценарии вынесены в test_lexical_contract. Здесь достаточно записей
Page в памяти.
"""

import math
import unittest
from unittest.mock import patch

from rank_bm25 import BM25Okapi

from yearproj.corpus.corpus_loader import Page
from yearproj.retrieval.lexical_retrieval import (
    BM25Retriever,
    LexicalRetriever,
    tokenize,
)


class TokenizeTest(unittest.TestCase):
    """Проверки общего правила токенизации запросов и страниц."""

    def test_preserves_order_and_repeated_tokens(self) -> None:
        """Фраза с повторами сохраняет порядок после удаления пунктуации.

        Это защищает частоты токенов и предотвращает преобразование
        вывода токенизатора в множество.
        """
        self.assertEqual(tokenize("Кран, кран! Клапан."), [
            "кран", "кран", "клапан",
        ])

    def test_lowercases_russian_and_english_words(self) -> None:
        """Двуязычная строка даёт кириллицу и латиницу в нижнем регистре.

        Проверка выявляет потерю кириллицы при ASCII-токенизации.
        """
        self.assertEqual(tokenize("ПОМПА Pump ЁМКОСТЬ"), [
            "помпа", "pump", "ёмкость",
        ])

    def test_splits_codes_and_hyphenated_terms(self) -> None:
        """Точка делит F.49, дефис делит насос-фильтр, F49 целиком.

        Числа остаются токенами. Проверка фиксирует различие двух
        вариантов кода перед будущими экспериментами с нормализацией.
        """
        self.assertEqual(tokenize("F.49 F49 насос-фильтр 220 В"), [
            "f", "49", "f49", "насос", "фильтр", "220", "в",
        ])


class BM25RetrieverTest(unittest.TestCase):
    """Проверки оценок и особенностей конкретной модели BM25.

    Attributes:
        pages: Три синтетические страницы, где разные редкие термины
            принадлежат разным PDF, а MAN-1 и MAN-10 имеют общую часть ID.
        retriever: Индекс, заново созданный на этих страницах для теста.
    """

    def setUp(self) -> None:
        """Подготовить маленький корпус с одним редким кодом ошибки."""
        self.pages = [
            Page("MAN-1", 1, "Давление в контуре"),
            Page("MAN-1", 2, "Ошибка F49", "pressure-error"),
            Page("MAN-10", 1, "Проверьте фильтр"),
        ]
        self.retriever = BM25Retriever(self.pages)

    def test_ranks_rare_term_first_and_preserves_page_fields(self) -> None:
        """F49 встречается на одной странице из трёх и имеет IDF > 0.

        Она должна получить первый ранг и сохранить поля страницы.
        Это выявляет сбой соответствия оценки исходной записи Page.
        """
        # Для N=3 и df=1 исходный IDF равен log(2.5/1.5) > 0.
        result = self.retriever.search("F49")[0]
        self.assertEqual(
            (result.doc_id, result.page_num, result.page_id, result.text),
            ("MAN-1", 2, "pressure-error", "Ошибка F49"),
        )
        self.assertEqual(result.rank, 1)
        self.assertGreater(result.score, 0.0)

    def test_scores_match_direct_bm25okapi_call(self) -> None:
        """Неповторяющиеся ключи связывают оценки с прямым расчётом.

        Для запроса с повтором F49 оценки должны совпасть при заданных
        k1, b и epsilon. Тест выявляет потерю повтора или параметра.
        """
        options = {"k1": 2.0, "b": 0.4, "epsilon": 0.3}
        # Общий токен есть на всех страницах, его IDF использует epsilon.
        pages = [
            Page(page.doc_id, page.page_num, f"Инструкция {page.text}")
            for page in self.pages
        ]
        retriever = BM25Retriever(pages, **options)
        query = "F49 F49 фильтр инструкция"

        # Прямой вызов не использует код поиска и сортировки ретривера.
        direct = BM25Okapi(
            [tokenize(page.text) for page in pages], **options
        ).get_scores(tokenize(query))
        expected = {
            (page.doc_id, page.page_num): score
            for page, score in zip(pages, direct, strict=True)
        }
        results = retriever.search(query)
        self.assertEqual(len(results), len(pages))
        for result in results:
            score = expected[(result.doc_id, result.page_num)]
            self.assertAlmostEqual(result.score, float(score), places=12)

    def test_invalid_model_parameters_are_rejected(self) -> None:
        """Недопустимые параметры BM25 дают ошибки на этапе индексации.

        Нулевой k1, b больше 1 и бесконечный epsilon нарушают
        оговорённые диапазоны. Тест предотвращает некорректный score.
        """
        invalid: tuple[tuple[str, dict[str, float]], ...] = (
            ("k1", {"k1": 0.0}),
            ("b", {"b": 1.1}),
            ("epsilon", {"epsilon": math.inf}),
        )
        for name, parameters in invalid:
            with self.subTest(parameter=name):
                with self.assertRaisesRegex(ValueError, name):
                    BM25Retriever(self.pages, **parameters)

    def test_zero_scores_with_overlap_still_return_results(self) -> None:
        """Токен с df=1 при N=2 совпадает, хотя его IDF равна нулю.

        Ожидаются обе страницы с нулевой оценкой. Это отличает
        реальное лексическое пересечение от отсутствия совпадений.
        """
        pages = [Page("MAN-1", 1, "клапан"), Page("MAN-2", 1, "гайка")]
        results = BM25Retriever(pages).search("клапан")
        self.assertEqual([hit.score for hit in results], [0.0, 0.0])
        self.assertEqual([hit.doc_id for hit in results], ["MAN-1", "MAN-2"])

    def test_negative_scores_can_rank_below_a_zero_score(self) -> None:
        """Частый токен даёт отрицательные оценки, пропуск даёт ноль.

        Ожидается порядок 4, 1, 2, 3. Тест ловит отсечение по score > 0
        или принудительный перенос страниц без совпадений вниз.
        """
        pages = [
            Page("MAN-1", 1, "common shim"),
            Page("MAN-1", 2, "common shim"),
            Page("MAN-1", 3, "common"),
            Page("MAN-1", 4, "shim"),
        ]
        results = BM25Retriever(pages).search("common")
        # Оба термина имеют IDF log(1.5/3.5). При epsilon=0.25
        # поправка остаётся отрицательной. Для страниц 1 и 2 множитель
        # длины одинаков, у более короткой страницы 3 модуль выше.
        expected_idf = 0.25 * math.log(1.5 / 3.5)
        self.assertEqual([hit.page_num for hit in results], [4, 1, 2, 3])
        self.assertEqual(results[0].score, 0.0)
        self.assertAlmostEqual(results[2].score, results[1].score, places=12)
        # Средняя длина 1.5, частота 1. При длинах 2 и 1
        # знаменатели BM25 равны соответственно 2.875 и 2.125.
        self.assertAlmostEqual(
            results[1].score, expected_idf * 2.5 / 2.875, places=12
        )
        self.assertAlmostEqual(
            results[3].score, expected_idf * 2.5 / 2.125, places=12
        )

    def test_reuses_single_index_for_repeated_requests(self) -> None:
        """Один индекс обслуживает глобальные и локальные запросы.

        Проверка вызовов конструктора выявляет случайную переиндексацию
        при повторном поиске или смене фильтра документа.
        """
        with patch(
            "yearproj.retrieval.lexical_retrieval.BM25Okapi", wraps=BM25Okapi
        ) as factory:
            retriever: LexicalRetriever = BM25Retriever(iter(self.pages))
            first = retriever.search("F49")
            self.assertEqual(retriever.search("F49"), first)
            self.assertTrue(retriever.search("фильтр", doc_id="MAN-10"))
        factory.assert_called_once()


if __name__ == "__main__":
    unittest.main()
