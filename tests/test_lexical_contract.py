"""Проверки контракта, общие для BM25 и TF-IDF.

Обе реализации получают одинаковые записи Page. Проверки охватывают
состав индекса, фильтрацию, ошибки и ранжирование при равных
оценках. Численные свойства каждой модели проверяются отдельно.
"""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from textwrap import dedent

from yearproj.corpus.corpus_loader import Page
from yearproj.retrieval.lexical_retrieval import BM25Retriever
from yearproj.retrieval.tfidf_retrieval import TfidfRetriever

RETRIEVERS = (BM25Retriever, TfidfRetriever)


class LexicalContractTest(unittest.TestCase):
    """Одинаковые сценарии API для двух лексических моделей.

    Attributes:
        pages: Синтетический корпус из двух PDF и трёх страниц.
    """

    def setUp(self) -> None:
        """Подготовить корпус с разными терминами в MAN-1 и MAN-10."""
        self.pages = [
            Page("MAN-1", 1, "Нормальное давление"),
            Page("MAN-1", 2, "Ошибка F49", "ошибка-49"),
            Page("MAN-10", 1, "Проверьте фильтр"),
        ]

    def test_empty_tokenless_or_out_of_vocabulary_queries(self) -> None:
        """Пустые и незнакомые запросы дают пустой список.

        Набор включает пробелы, пунктуацию и токен вне словаря.
        Это защищает от выдачи произвольных страниц по нулевому вектору.
        """
        for model in RETRIEVERS:
            retriever = model(self.pages)
            for query in ("", " \t", "-!?", "шестерня"):
                with self.subTest(model=model.__name__, query=query):
                    self.assertEqual(retriever.search(query), [])

    def test_empty_corpus_has_explicit_error(self) -> None:
        """Пустой корпус и две страницы без токенов дают ValueError.

        Счётчик исключений различает оба входа. Проверка предохраняет
        от исключений низкого уровня при вычислении пустого словаря.
        """
        empty_texts = [Page("MAN-1", 1, ""), Page("MAN-2", 1, "!")]
        for model in RETRIEVERS:
            for pages in ([], empty_texts):
                with self.subTest(model=model.__name__, count=len(pages)):
                    with self.assertRaisesRegex(
                        ValueError, f"исключено страниц: {len(pages)}"
                    ):
                        model(pages)

    def test_same_indexable_pages_and_known_empty_document(self) -> None:
        """Обе модели индексируют две страницы из четырёх.

        Пробелы и пунктуация исключаются даже при расположении между
        валидными страницами. PDF без токенов остаётся известным,
        а входные записи и их номера страниц сохраняются.
        """
        pages = [
            Page("MAN-1", 1, "Шайба"),
            Page("MAN-10", 1, " \t"),
            Page("MAN-2", 1, "Гайка"),
            Page("MAN-10", 2, "..."),
        ]
        original = tuple(pages)
        for model in RETRIEVERS:
            with self.subTest(model=model.__name__):
                retriever = model(iter(pages))
                # Запрос с совпадением даёт все кандидаты, включая ноль.
                results = retriever.search("шайба")
                self.assertEqual(
                    {(hit.doc_id, hit.page_num) for hit in results},
                    {("MAN-1", 1), ("MAN-2", 1)},
                )
                self.assertEqual(retriever.excluded_page_count, 2)
                self.assertEqual(
                    retriever.search("шайба", doc_id="MAN-10"), []
                )
                self.assertEqual(tuple(pages), original)

    def test_rejects_duplicate_and_noncanonical_page_keys(self) -> None:
        """Обе модели проверяют ключи перед индексацией.

        Две одинаковые записи и ID MAN-01 отклоняются. Это защищает
        уникальность результатов и числовую сортировку MAN ID.
        """
        for model in RETRIEVERS:
            with self.subTest(model=model.__name__):
                page = self.pages[0]
                with self.assertRaisesRegex(ValueError, "Повторный ключ"):
                    model([page, page])
                with self.assertRaisesRegex(ValueError, "Неканонический"):
                    model([Page("MAN-01", 1, "Шайба")])

    def test_filter_preserves_global_scores_and_renumbers_ranks(
        self,
    ) -> None:
        """Оценки внутри MAN-1 совпадают с его глобальными оценками.

        Запрос использует токены двух PDF. Сверка оценок и новых
        рангов выявляет локальный пересчёт IDF и потерю места в выдаче.
        """
        for model in RETRIEVERS:
            with self.subTest(model=model.__name__):
                retriever = model(self.pages)
                global_hits = retriever.search("фильтр F49")
                filtered = retriever.search("фильтр F49", doc_id="MAN-1")
                expected = [
                    hit for hit in global_hits if hit.doc_id == "MAN-1"
                ]
                self.assertEqual([hit.rank for hit in filtered], [1, 2])
                self.assertEqual(
                    [hit.page_num for hit in filtered],
                    [hit.page_num for hit in expected],
                )
                for actual, reference in zip(filtered, expected, strict=True):
                    self.assertAlmostEqual(
                        actual.score, reference.score, places=12
                    )

    def test_filter_rejects_global_overlap_outside_requested_document(
        self,
    ) -> None:
        """Токен из MAN-10 встречается только вне кандидатов MAN-1.

        Ожидается пустой поиск по MAN-1 и один результат по MAN-10.
        Это выявляет сопоставление ID по подстроке или проверку
        пересечения по всему корпусу после фильтрации.
        """
        for model in RETRIEVERS:
            with self.subTest(model=model.__name__):
                retriever = model(self.pages)
                self.assertEqual(
                    retriever.search("фильтр", doc_id="MAN-1"), []
                )
                results = retriever.search("фильтр", doc_id="MAN-10")
                self.assertEqual([hit.doc_id for hit in results], ["MAN-10"])

    def test_invalid_search_parameters_raise_before_empty_result(
        self,
    ) -> None:
        """Некорректный лимит и неизвестный ID выявляются даже без токенов.

        Пустой запрос отделяет валидацию аргументов от оценки
        содержимого. Bool и дробь не становятся целыми лимитами.
        """
        for model in RETRIEVERS:
            retriever = model(self.pages)
            with self.subTest(model=model.__name__, doc_id="MAN-9"):
                with self.assertRaisesRegex(ValueError, "Неизвестный doc_id"):
                    retriever.search("", doc_id="MAN-9")
            for top_k in (-1, 0, 1.5, True):
                with self.subTest(model=model.__name__, top_k=top_k):
                    with self.assertRaisesRegex(ValueError, "top_k"):
                        retriever.search(
                            "", top_k=top_k  # type: ignore[arg-type]
                        )

    def test_top_k_and_result_fields(self) -> None:
        """Лимит обрезает выдачу и сохраняет ключи и исходный текст.

        В трёх страницах только одна содержит F49. Она сохраняет
        page_id и ранг 1. Лимит больше корпуса не добавляет дубликаты.
        """
        for model in RETRIEVERS:
            with self.subTest(model=model.__name__):
                retriever = model(self.pages)
                results = retriever.search("F49", top_k=20)
                self.assertEqual([hit.rank for hit in results], [1, 2, 3])
                self.assertEqual(
                    len({(hit.doc_id, hit.page_num) for hit in results}), 3
                )
                self.assertEqual(
                    retriever.search("F49", top_k=1), results[:1]
                )
                hit = results[0]
                self.assertEqual(
                    (hit.doc_id, hit.page_num, hit.page_id, hit.text),
                    ("MAN-1", 2, "ошибка-49", "Ошибка F49"),
                )

    def test_ties_use_numeric_id_then_page_number(self) -> None:
        """Идентичный текст даёт равные оценки при любой перестановке.

        MAN-2 идёт перед MAN-10, страницы MAN-2 сортируются по номеру.
        Так результат не зависит от порядка входного корпуса.
        """
        pages = [
            Page("MAN-10", 1, "насос"),
            Page("MAN-2", 9, "насос"),
            Page("MAN-2", 2, "насос"),
        ]
        expected = [("MAN-2", 2), ("MAN-2", 9), ("MAN-10", 1)]
        for model in RETRIEVERS:
            for order in (pages, list(reversed(pages))):
                with self.subTest(model=model.__name__, first=order[0]):
                    results = model(order).search("насос")
                    self.assertEqual(
                        [(hit.doc_id, hit.page_num) for hit in results],
                        expected,
                    )
                    self.assertEqual(len({hit.score for hit in results}), 1)


    def test_import_does_not_read_data_or_build_indexes(self) -> None:
        """Импорт обеих моделей проходит без чтения данных и индексации.

        Новый процесс запрещает файловый ввод-вывод приложения
        и создание обоих индексов. Он должен завершиться тихо
        и оставить временную директорию пустой.
        """
        src = Path(__file__).resolve().parents[1] / "src"
        script = dedent('''
            import builtins
            from pathlib import Path

            import rank_bm25
            from sklearn.feature_extraction import text

            def denied(*args: object, **kwargs: object) -> None:
                """Запретить чтение данных и построение индекса."""
                raise AssertionError("Нежелательная операция при импорте")

            builtins.open = Path.open = denied
            rank_bm25.BM25Okapi = text.TfidfVectorizer = denied
            import yearproj.retrieval.lexical_retrieval
            import yearproj.retrieval.tfidf_retrieval
        ''')

        # Сохраняем внешние пути пакетов при смене рабочей директории.
        import_paths = [str(src)]
        import_paths.extend(
            str(Path(entry).resolve())
            for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep)
            if entry
        )
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-B", "-c", script],
                cwd=directory,
                env={
                    **os.environ, "PYTHONPATH": os.pathsep.join(import_paths)
                },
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
