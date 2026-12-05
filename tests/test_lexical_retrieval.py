"""Тесты лексического поиска на небольших синтетических страницах.

Проверяем общий контракт поиска и отдельно свойства BM25Okapi:
точность оценок, глобальную статистику и повторное использование
индекса. Для этих сценариев достаточно записей Page в памяти.
"""

import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from textwrap import dedent
from unittest.mock import patch

from rank_bm25 import BM25Okapi

from yearproj.corpus_loader import Page
from yearproj.lexical_retrieval import (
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
    """Проверки контракта поиска и оценок конкретной модели BM25.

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

    def test_empty_or_tokenless_query_returns_no_results(self) -> None:
        """Пустой, пробельный и пунктуационный запросы дают пустой список.

        Лимит не заполняется страницами с нулевыми оценками,
        когда у запроса вообще нет токенов.
        """
        for query in ("", "  \t", "-!?"):
            with self.subTest(query=query):
                self.assertEqual(self.retriever.search(query), [])

    def test_query_without_overlap_returns_no_results(self) -> None:
        """Неизвестный словарю токен не даёт результатов в общем поиске.

        Проверка защищает от произвольной выдачи при полном отсутствии
        лексических совпадений.
        """
        self.assertEqual(self.retriever.search("шестерня"), [])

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

    def test_empty_corpus_has_explicit_error(self) -> None:
        """Пустой список страниц даёт ValueError с нулём исключений.

        Это отличает ошибку входа от деления на ноль в BM25Okapi.
        """
        with self.assertRaisesRegex(ValueError, "исключено страниц: 0"):
            BM25Retriever([])

    def test_corpus_with_only_tokenless_pages_has_explicit_error(
        self,
    ) -> None:
        """Корпус из двух страниц без токенов даёт понятную ошибку.

        Счётчик в сообщении показывает, почему непустой список
        страниц не позволил построить индекс.
        """
        pages = [Page("MAN-1", 1, ""), Page("MAN-2", 1, "!")]
        with self.assertRaisesRegex(ValueError, "исключено страниц: 2"):
            BM25Retriever(pages)

    def test_excludes_tokenless_pages_but_keeps_document_known(
        self,
    ) -> None:
        """Две страницы без токенов пропускаются, их PDF остаётся известен.

        Поиск по этому PDF пуст. Счётчик равен двум, переданный список
        страниц и исходные тексты не изменяются.
        """
        pages = [
            Page("MAN-1", 1, "Шайба"),
            Page("MAN-2", 1, " \t"),
            Page("MAN-2", 2, "..."),
        ]
        original = tuple(pages)
        retriever = BM25Retriever(pages)
        self.assertEqual(retriever.excluded_page_count, 2)
        self.assertEqual(tuple(pages), original)
        results = retriever.search("шайба")
        self.assertEqual(
            [(item.doc_id, item.page_num) for item in results],
            [("MAN-1", 1)],
        )
        self.assertEqual(retriever.search("шайба", doc_id="MAN-2"), [])

    def test_rejects_duplicate_page_keys(self) -> None:
        """Две страницы с одинаковым ключом дают явную ошибку.

        Это предотвращает двойное попадание одной физической
        страницы в выдачу, даже если записи Page созданы без загрузчика.
        """
        with self.assertRaisesRegex(ValueError, "Повторный ключ"):
            BM25Retriever([self.pages[0], self.pages[0]])

    def test_filter_keeps_global_scores_and_renumbers_ranks(self) -> None:
        """Фильтр MAN-1 сохраняет оценки из глобального индекса.

        Две страницы сохраняют свой относительный порядок и получают
        ранги 1 и 2. Это выявляет пересчёт IDF на одном документе.
        """
        global_hits = self.retriever.search("фильтр F49")
        filtered = self.retriever.search("фильтр F49", doc_id="MAN-1")
        expected = [hit for hit in global_hits if hit.doc_id == "MAN-1"]
        self.assertEqual(
            [(hit.page_num, hit.score) for hit in filtered],
            [(hit.page_num, hit.score) for hit in expected],
        )
        self.assertEqual([hit.rank for hit in filtered], [1, 2])

    def test_man_1_does_not_match_man_10(self) -> None:
        """Токен фильтр есть только в MAN-10 при общем словаре.

        Поиск по MAN-1 должен быть пустым. Тест обнаруживает
        сопоставление ID по подстроке или проверку пересечения
        по всему индексу вместо набора кандидатов.
        """
        self.assertEqual(self.retriever.search("фильтр", doc_id="MAN-1"), [])
        self.assertEqual(
            [hit.doc_id for hit in self.retriever.search(
                "фильтр", doc_id="MAN-10"
            )],
            ["MAN-10"],
        )

    def test_unknown_doc_id_raises_value_error(self) -> None:
        """Отсутствующий MAN-9 даёт ValueError даже при пустом запросе.

        Ошибка параметра не должна выглядеть как корректный запрос
        с пустой выдачей.
        """
        with self.assertRaisesRegex(ValueError, "Неизвестный doc_id"):
            self.retriever.search("", doc_id="MAN-9")

    def test_rejects_invalid_top_k(self) -> None:
        """Отрицательный, нулевой, дробный и bool-лимиты отклоняются.

        Проверка на пустом запросе гарантирует, что валидация идёт
        перед возможным ранним возвратом результата.
        """
        for top_k in (-1, 0, 1.5, True):
            with self.subTest(top_k=top_k):
                with self.assertRaisesRegex(ValueError, "top_k"):
                    # Дробный лимит намеренно нарушает аннотацию.
                    self.retriever.search(
                        "", top_k=top_k  # type: ignore[arg-type]
                    )

    def test_top_k_caps_results_at_candidate_count(self) -> None:
        """Большой лимит возвращает только три уникальные страницы.

        Лимит один оставляет первый ранг. Оба случая защищают
        срез при короткой выдаче и ограничение числа результатов.
        """
        results = self.retriever.search("F49", top_k=20)
        self.assertEqual([hit.rank for hit in results], [1, 2, 3])
        self.assertEqual(
            len({(hit.doc_id, hit.page_num) for hit in results}), 3
        )
        self.assertEqual(self.retriever.search("F49", top_k=1), results[:1])

    def test_ties_use_numeric_document_id_then_page_number(self) -> None:
        """Одинаковые страницы дают равные оценки в разном порядке входа.

        Ожидается MAN-2 перед MAN-10 и возрастание номеров страниц
        внутри MAN-2. Это исключает строковую сортировку ID.
        """
        pages = [
            Page("MAN-10", 1, "насос"),
            Page("MAN-2", 9, "насос"),
            Page("MAN-2", 2, "насос"),
        ]
        expected = [("MAN-2", 2), ("MAN-2", 9), ("MAN-10", 1)]
        for order in (pages, list(reversed(pages))):
            results = BM25Retriever(order).search("насос")
            self.assertEqual(
                [(hit.doc_id, hit.page_num) for hit in results], expected
            )
            self.assertEqual(len({hit.score for hit in results}), 1)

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
            "yearproj.lexical_retrieval.BM25Okapi", wraps=BM25Okapi
        ) as factory:
            retriever: LexicalRetriever = BM25Retriever(iter(self.pages))
            first = retriever.search("F49")
            self.assertEqual(retriever.search("F49"), first)
            self.assertTrue(retriever.search("фильтр", doc_id="MAN-10"))
        factory.assert_called_once()

    def test_import_does_not_read_files_or_build_index(self) -> None:
        """Импорт в чистом процессе проходит без чтения и индексации.

        Файловые операции приложения и BM25Okapi подменены функцией,
        вызывающей ошибку. Импорт должен завершиться тихо и оставить
        временный каталог пустым.
        """
        src = Path(__file__).resolve().parents[1] / "src"
        script = dedent('''
            import builtins
            from pathlib import Path

            import rank_bm25

            def denied(*args: object, **kwargs: object) -> None:
                """Запретить ввод-вывод приложения и построение индекса."""
                raise AssertionError("Нежелательная операция при импорте")

            builtins.open = Path.open = rank_bm25.BM25Okapi = denied
            import yearproj.lexical_retrieval
        ''')

        # Новый процесс исключает использование кэшированного импорта.
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-B", "-c", script],
                cwd=directory,
                env={**os.environ, "PYTHONPATH": str(src)},
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            self.assertEqual(list(Path(directory).iterdir()), [])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((result.stdout, result.stderr), ("", ""))


if __name__ == "__main__":
    unittest.main()
