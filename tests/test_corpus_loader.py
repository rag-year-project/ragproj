"""Проверки контракта загрузки и валидации постраничного корпуса.

Набор передаёт публичному load_corpus временные манифесты и JSONL.
Минимальные синтетические примеры изолируют ошибки конкретных полей
и проверяют отчёт, сохранность текста и отсутствие операций с данными
при импорте. Тесты работают без доступа к PDF и корпусу проекта.
"""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path

from yearproj.corpus.corpus_loader import (
    Corpus,
    CorpusValidationError,
    ValidationReport,
    load_corpus,
)


class CorpusLoaderTest(unittest.TestCase):
    """Сценарии проверки загрузчика на изолированных файлах.

    Attributes:
        root: Отдельная временная директория для каждого сценария.
        manifest: Абсолютный путь к синтетическому манифесту.
        pages: Абсолютный путь к синтетическому JSONL.
    """
    def setUp(self) -> None:
        """Создать временный каталог и базовый манифест на одну страницу.

            Каталог удаляется средствами unittest даже после сбоя теста.
        """
        temporary_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_dir.cleanup)
        # Абсолютный путь пригодится для теста со сменой каталога.
        self.root = Path(temporary_dir.name).resolve()
        self.manifest = self.root / "corpus_manifest.json"
        self.pages = self.root / "corpus_pages.jsonl"
        self.write_manifest([{"doc_id": "MAN-1", "pages_count": 1}])

    def write_manifest(self, documents: list[dict[str, object]]) -> None:
        """Записать записи документов в манифест JSON.

        Args:
            documents: Словари полей, включая намеренно неверные значения.
        """
        self.manifest.write_text(json.dumps(documents), encoding="utf-8")

    def write_pages(self, *pages: dict[str, object]) -> None:
        """Записать страницы построчно в JSONL с кодировкой UTF-8.

        Args:
            pages: Словари полей. Каждый словарь занимает ровно одну строку.
        """
        self.pages.write_text(
            "".join(
                json.dumps(page, ensure_ascii=False) + "\n" for page in pages
            ),
            encoding="utf-8",
        )

    def page(
        self,
        doc_id: str = "MAN-1",
        page_num: object = 1,
        text: object = "Текст инструкции " * 10,
    ) -> dict[str, object]:
        """Подготовить запись страницы для тестового входа.

        Args:
            doc_id: ID документа.
            page_num: Физический номер или значение для негативного теста.
            text: Текст или значение для проверки недопустимого типа.

        Returns:
            Словарь полей для сериализации в JSONL.
        """
        return {"doc_id": doc_id, "page_num": page_num, "text": text}

    def load(
        self, *, diagnostic: bool = False, short_text_threshold: int = 100
    ) -> Corpus:
        """Загрузить временные входы через публичный интерфейс.

        Args:
            diagnostic: Вернуть неполный результат при ошибках.
            short_text_threshold: Порог предупреждения о короткой странице.

        Returns:
            Результат проверки временных файлов.

        Raises:
            CorpusValidationError: Строгий режим обнаружил ошибки.
        """
        return load_corpus(
            self.manifest,
            self.pages,
            diagnostic=diagnostic,
            short_text_threshold=short_text_threshold,
        )

    def rejected(self, code: str) -> ValidationReport:
        """Проверить отклонение корпуса в строгом режиме.

        Args:
            code: Код критической ошибки, ожидаемый в отчёте.

        Returns:
            Отчёт из исключения для дополнительных проверок в тесте.
        """
        with self.assertRaises(CorpusValidationError) as raised:
            self.load()
        report = raised.exception.report
        self.assertIn(code, [issue.code for issue in report.errors])
        self.assertFalse(report.ready_for_experiment)
        return report

    def test_complete_corpus_uses_manifest_counts_and_preserves_text(
        self,
    ) -> None:
        """Проверить загрузку двух документов с тремя страницами.

        Абсолютные пути работают после смены директории. Текст с пробелами
        сохраняется, объём берётся из манифеста, хеши сверяются с байтами.
        Это выявляет привязку путей к CWD или незаметную очистку текста.
        """
        self.write_manifest([
            {"doc_id": "MAN-1", "pages_count": 2},
            {"doc_id": "MAN-10", "pages_count": 1},
        ])
        original = "  Калибровка: F.49\t\n"
        self.write_pages(
            self.page(text=original),
            self.page(page_num=2),
            self.page("MAN-10"),
        )
        other = self.root / "unrelated-directory"
        other.mkdir()
        # Проверяем, что загрузчик не ищет данные относительно CWD.
        with chdir(other):
            corpus = self.load()
        report = corpus.report
        self.assertTrue(report.ready_for_experiment)
        self.assertEqual(
            (report.actual_documents, report.actual_pages),
            (2, 3),
        )
        self.assertEqual(
            (report.expected_documents, report.expected_pages),
            (2, 3),
        )
        self.assertEqual(corpus.pages[0].text, original)
        # Сверяем хеши байтов независимо от способа разбора JSON.
        self.assertEqual(report.sha256, {
            "manifest": hashlib.sha256(self.manifest.read_bytes()).hexdigest(),
            "pages": hashlib.sha256(self.pages.read_bytes()).hexdigest(),
        })

    def test_missing_file(self) -> None:
        """Проверить ошибку для отсутствующего файла страниц.

        Манифест доступен, поэтому отчёт сохраняет его объём и хеш.
        Так отсутствие JSONL не маскируется под пустой корпус.
        """
        report = self.rejected("missing_file")
        self.assertEqual(set(report.sha256), {"manifest"})
        self.assertEqual(report.expected_pages, 1)

    def test_invalid_jsonl_does_not_hide_later_records(self) -> None:
        """Проверить одну битую и одну правильную строки JSONL.

        Отчёт отмечает ошибку в первой строке, но учитывает вторую.
        Так синтаксическая ошибка не скрывает остальные записи файла.
        """
        self.write_pages(self.page())
        # Ошибка в начале файла проверяет продолжение разбора.
        self.pages.write_bytes(b'{invalid}\n' + self.pages.read_bytes())
        report = self.rejected("invalid_jsonl")
        self.assertEqual(report.errors[0].line, 1)
        self.assertEqual(report.actual_pages, 1)

    def test_invalid_manifest_json(self) -> None:
        """Проверить отказ разобрать манифест с литералом NaN.

        Отчёт относит находку к синтаксису и оставляет объём неизвестным.
        Это защищает от расширений JSON, которые Python допускает по умолчанию.
        """
        self.manifest.write_text('[{"doc_id": NaN}]', encoding="utf-8")
        self.write_pages(self.page())
        report = self.rejected("invalid_manifest_json")
        self.assertIsNone(report.expected_pages)

    def test_duplicate_manifest_document(self) -> None:
        """Отклонить два одинаковых документа в манифесте.

        Ожидается duplicate_document. Это защищает ожидаемое покрытие
        от молчаливой перезаписи записи с тем же ID.
        """
        self.write_manifest([{"doc_id": "MAN-1", "pages_count": 1}] * 2)
        self.write_pages(self.page())
        self.rejected("duplicate_document")

    def test_unknown_doc_id(self) -> None:
        """Отклонить страницу MAN-99 при манифесте с одним MAN-1.

        Ожидается unknown_doc_id. Чужой документ не входит в корпус.
        """
        self.write_pages(self.page("MAN-99"))
        self.rejected("unknown_doc_id")

    def test_duplicate_page_is_reported_with_its_line_and_key(self) -> None:
        """Проверить две записи одной физической страницы.

        Отчёт должен указать ключ и строку дубля и принять одну страницу.
        Повторная запись не завышает покрытие.
        """
        self.write_pages(self.page(), self.page())
        report = self.rejected("duplicate_page")
        issue = next(
            item for item in report.errors if item.code == "duplicate_page"
        )
        self.assertEqual(
            (issue.line, issue.doc_id, issue.page_num),
            (2, "MAN-1", 1),
        )
        self.assertEqual(report.actual_pages, 1)

    def test_missing_pages_and_documents(self) -> None:
        """Выявить пропуск страницы и полностью отсутствующий PDF.

        Страницы 1 и 3 оставляют пробел во внутреннем диапазоне MAN-1.
        Отчёт перечисляет этот пробел и весь диапазон MAN-2.
        """
        self.write_manifest([
            {"doc_id": "MAN-1", "pages_count": 3},
            {"doc_id": "MAN-2", "pages_count": 2},
        ])
        self.write_pages(self.page(), self.page(page_num=3))
        report = self.rejected("incomplete_corpus")
        self.assertEqual(
            report.missing_pages,
            {"MAN-1": (2,), "MAN-2": (1, 2)},
        )

    def test_invalid_page_numbers(self) -> None:
        """Отклонить неверные типы и номера вне диапазона одного PDF.

        Вход включает bool и дробное представление целого. Ожидается
        invalid_page_num для каждого значения без приведения типов.
        """
        # True и 1.0 численно равны 1, но нарушают контракт номера.
        for value in (0, -1, True, "1", 1.0, 2, None):
            with self.subTest(value=value):
                self.write_pages(self.page(page_num=value))
                self.rejected("invalid_page_num")

    def test_invalid_text_type(self) -> None:
        """Отклонить null в поле текста.

        Ожидается invalid_page, иначе отсутствие текста смешалось бы
        с допустимой пустой строкой, полученной при извлечении.
        """
        self.write_pages(self.page(text=None))
        self.rejected("invalid_page")

    def test_empty_text_is_preserved_as_warning(self) -> None:
        """Проверить страницу, состоящую из пробельных символов.

        Страница остаётся в корпусе без правок. Предупреждение empty_text
        не превращает полный корпус в неполный.
        """
        self.write_pages(self.page(text=" \t\n"))
        corpus = self.load()
        self.assertTrue(corpus.report.ready_for_experiment)
        self.assertEqual(corpus.pages[0].text, " \t\n")
        self.assertEqual(
            [issue.code for issue in corpus.report.warnings],
            ["empty_text"],
        )

    def test_control_characters_are_preserved_as_warning(self) -> None:
        """Проверить распознавание управляющего символа U+0003.

        Предупреждение сохраняет исходный текст. Подстрока с табуляцией
        и переносом строки моделирует допустимую структуру извлечения.
        """
        original = "Код\x03 ошибки\t\n"
        self.write_pages(self.page(text=original))
        corpus = self.load(short_text_threshold=0)
        self.assertEqual(corpus.pages[0].text, original)
        self.assertEqual(
            [issue.code for issue in corpus.report.warnings],
            ["control_characters"],
        )

    def test_short_text_excludes_spaces_and_has_configurable_threshold(
        self,
    ) -> None:
        """Проверить длину текста из двух непробельных символов.

        При пороге три должно быть предупреждение, при двух его нет.
        Так тест фиксирует подсчёт и строгое сравнение с порогом.
        """
        self.write_pages(self.page(text="A   \n  B"))
        report = self.load(short_text_threshold=3).report
        self.assertEqual(
            [issue.code for issue in report.warnings],
            ["short_text"],
        )
        self.assertEqual(self.load(short_text_threshold=2).report.warnings, [])

    def test_man_1_does_not_match_man_10(self) -> None:
        """Исключить совпадение MAN-1 с каноническим MAN-10.

        Отчёт отклоняет чужой ID и оставляет страницу MAN-10 пропущенной.
        Это регрессия прежнего сопоставления по подстроке.
        """
        self.write_manifest([{"doc_id": "MAN-10", "pages_count": 1}])
        self.write_pages(self.page("MAN-1"))
        report = self.rejected("unknown_doc_id")
        self.assertEqual(report.missing_pages, {"MAN-10": (1,)})

    def test_legacy_ids_and_filenames_are_rejected_in_both_modes(self) -> None:
        """Проверить точное сравнение ID в двух режимах загрузчика.

        Временный манифест содержит исторические поля. Их значения
        и имена файлов отклоняются, даже когда они есть в метаданных.
        """
        self.write_manifest([{
            "doc_id": "MAN-16",
            "pages_count": 1,
            "filename": "MAN-16_Device.pdf",
            "previous_doc_id": "MAN-023",
            "previous_filename": "MAN-023_Device.pdf",
        }])
        # Исторические поля не расширяют множество разрешённых ID.
        for doc_id in (
            "MAN-023", "MAN-023_Device", "MAN-023_Device.pdf", "MAN-16_Device"
        ):
            with self.subTest(doc_id=doc_id):
                self.write_pages(self.page(doc_id))
                strict_report = self.rejected("unknown_doc_id")
                diagnostic = self.load(diagnostic=True)
                self.assertEqual(diagnostic.pages, ())
                self.assertEqual(
                    diagnostic.report.errors,
                    strict_report.errors,
                )
                self.assertEqual(
                    diagnostic.report.missing_pages,
                    {"MAN-16": (1,)},
                )
                self.assertFalse(diagnostic.report.ready_for_experiment)

    def test_diagnostic_returns_only_valid_pages_with_errors_and_warnings(
        self,
    ) -> None:
        """Проверить частичный результат диагностики на двух строках.

        Пустая каноническая страница принимается с предупреждением.
        Строка с неверным ID остаётся ошибкой и не заполняет пропуск.
        """
        self.write_manifest([{"doc_id": "MAN-1", "pages_count": 2}])
        self.write_pages(self.page(text=""), self.page("MAN-001", page_num=2))
        corpus = self.load(diagnostic=True)
        report = corpus.report
        self.assertEqual(
            [(page.doc_id, page.page_num) for page in corpus.pages],
            [("MAN-1", 1)],
        )
        self.assertEqual(report.actual_pages, 1)
        self.assertEqual(report.missing_pages, {"MAN-1": (2,)})
        self.assertEqual(
            [issue.code for issue in report.errors],
            ["unknown_doc_id", "incomplete_corpus"],
        )
        self.assertEqual(
            [issue.code for issue in report.warnings],
            ["empty_text"],
        )
        self.assertFalse(report.ready_for_experiment)

    def test_diagnostic_complete_corpus_remains_diagnostic(self) -> None:
        """Проверить полный синтетический корпус в диагностике.

        Отчёт принимает единственную страницу без ошибок, но готовность
        остаётся False. Диагностика не даёт допуск к запуску эксперимента.
        """
        self.write_pages(self.page())
        corpus = self.load(diagnostic=True)
        self.assertEqual(corpus.report.errors, [])
        self.assertEqual(corpus.report.actual_pages, 1)
        self.assertFalse(corpus.report.ready_for_experiment)

    def test_import_does_not_read_data_or_create_files(self) -> None:
        """Проверить импорт в отдельном процессе без доступа к данным.

        Процесс запускается в пустом каталоге с перехватом файлового I/O.
        Ожидаются успешный тихий импорт и отсутствие созданных файлов.
        """
        src = Path(__file__).resolve().parents[1] / "src"
        before = set(self.root.iterdir())
        # Свежий интерпретатор исключает попадание в кэш импорта.
        result = subprocess.run(
            [
                sys.executable, "-B", "-c",
                "from pathlib import Path\n"
                "def deny_io(*args: object, **kwargs: object) -> None:\n"
                "    \"\"\"Запретить явный файловый I/O при импорте.\"\"\"\n"
                "    raise AssertionError('file I/O during import')\n"
                "import builtins\n"
                "builtins.open = Path.open = deny_io\n"
                "import yearproj.corpus.corpus_loader\n",
            ],
            cwd=self.root,
            env={**os.environ, "PYTHONPATH": str(src)},
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((result.stdout, result.stderr), ("", ""))
        # Кроме запрета чтения проверяем отсутствие записанных файлов.
        self.assertEqual(set(self.root.iterdir()), before)


if __name__ == "__main__":
    unittest.main()
