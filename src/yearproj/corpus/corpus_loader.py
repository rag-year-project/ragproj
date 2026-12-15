"""Загрузить и проверить постраничный корпус технических инструкций.

Модуль служит границей между файлами проекта и поиском. Манифест
задаёт канонические ID и диапазоны физических страниц, JSONL хранит
текст. Загрузчик сверяет их, считает SHA-256 и формирует типизированные
записи Document и Page вместе с отчётом ValidationReport. Будущие
ретриверы получают коллекцию Page и могут работать без файлового
ввода-вывода. При импорте файлы корпуса не открываются.
"""

import hashlib
import io
import json
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeGuard


@dataclass(frozen=True)
class Document:
    """Ожидаемая структура одного PDF из манифеста.

    Attributes:
        doc_id: Канонический идентификатор документа.
        pages_count: Число физических страниц PDF по манифесту.
    """

    doc_id: str
    pages_count: int


@dataclass(frozen=True)
class Page:
    """Принятая страница со стабильным ключом поиска.

    Attributes:
        doc_id: Канонический идентификатор документа из манифеста.
        page_num: Физический номер страницы, начиная с единицы.
        text: Исходный текст записи JSONL без преобразований.
        page_id: Необязательная метка JSONL для трассировки. Идентичность
            страницы определяется парой doc_id и page_num.
    """

    doc_id: str
    page_num: int
    text: str
    page_id: str | None = None


@dataclass(frozen=True)
class Issue:
    """Диагностическая находка и её координаты.

    Attributes:
        code: Машиночитаемый код ошибки или предупреждения.
        message: Пояснение причины для пользователя.
        line: Номер строки JSONL, если проблема относится к строке.
        doc_id: Идентификатор документа, если его удалось определить.
        page_num: Физический номер страницы, если он известен.
    """

    code: str
    message: str
    line: int | None = None
    doc_id: str | None = None
    page_num: int | None = None


@dataclass
class ValidationReport:
    """Результаты проверки двух входных файлов.

    Attributes:
        diagnostic: Запрошен ли режим возврата частичного результата.
        sha256: Хеши прочитанных файлов под ключами manifest и pages.
        expected_documents: Число принятых документов в манифесте.
            Значение None означает, что манифест не удалось разобрать
            как непустой массив.
        expected_pages: Сумма заявленных страниц принятых документов
            либо None, если этот объём определить не удалось.
        actual_documents: Число документов с принятой страницей.
        actual_pages: Число уникальных принятых страниц.
        missing_pages: Отсутствующие номера по каждому документу.
        errors: Критические проблемы данных.
        warnings: Замечания о качестве текста принятых страниц.
    """

    diagnostic: bool
    sha256: dict[str, str] = field(default_factory=dict)
    expected_documents: int | None = None
    expected_pages: int | None = None
    actual_documents: int = 0
    actual_pages: int = 0
    missing_pages: dict[str, tuple[int, ...]] = field(default_factory=dict)
    errors: list[Issue] = field(default_factory=list)
    warnings: list[Issue] = field(default_factory=list)

    @property
    def ready_for_experiment(self) -> bool:
        """Проверить, успешно ли прошла строгая загрузка.

        Returns:
            True после строгой проверки без ошибок. Это только готовность
            относительно переданного манифеста. Подлинность PDF и разметку
            пилота этап эксперимента подтверждает отдельно.
        """
        return not self.diagnostic and not self.errors


@dataclass(frozen=True)
class Corpus:
    """Документы, страницы и отчёт одной проверки.

    Attributes:
        documents: Записи манифеста по каноническому ID.
        pages: Принятые страницы в порядке записи в JSONL.
        report: Диагностика входов, включая причины отклонения страниц.
    """

    documents: dict[str, Document]
    pages: tuple[Page, ...]
    report: ValidationReport


class CorpusValidationError(ValueError):
    """Ошибки строгой загрузки корпуса.

    Attributes:
        report: Полный отчёт для разбора всех найденных проблем.
    """

    def __init__(self, report: ValidationReport) -> None:
        """Сохранить отчёт и использовать первую ошибку в сообщении.

        Args:
            report: Отчёт строгой проверки с хотя бы одной ошибкой.
        """
        self.report = report
        super().__init__(
            f"Corpus validation failed: {report.errors[0].message}"
        )


def _read_bytes(
    path: Path, key: str, report: ValidationReport
) -> bytes | None:
    """Прочитать вход и записать SHA-256 прочитанных байтов.

    Args:
        path: Путь к входному файлу.
        key: Ключ файла в словаре хешей.
        report: Отчёт для хеша или ошибки файлового ввода-вывода.

    Returns:
        Байты файла или None, если их прочитать не удалось.
    """
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        report.errors.append(Issue("missing_file", f"Missing input: {path}"))
        return None
    except OSError as exc:
        report.errors.append(
            Issue("unreadable_file", f"Cannot read {path}: {exc}")
        )
        return None
    # Хешируем те же байты, из которых затем разбираем данные.
    report.sha256[key] = hashlib.sha256(raw).hexdigest()
    return raw


def _reject_constant(value: str) -> None:
    """Отклонить специальные числовые литералы вне JSON.

    Args:
        value: Литерал NaN, Infinity или -Infinity от декодера.

    Raises:
        ValueError: Литерал отсутствует в стандартном JSON.
    """
    raise ValueError(f"Invalid JSON constant: {value}")


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Собрать объект JSON, проверив уникальность полей.

    Args:
        pairs: Пары ключей и значений в порядке исходной записи.

    Returns:
        Словарь с исходными значениями.

    Raises:
        ValueError: Имя поля повторяется, например два поля doc_id.
    """
    obj = {}
    # Обычный JSON-декодер молча оставил бы последнее значение ключа.
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Repeated JSON key: {key!r}")
        obj[key] = value
    return obj


def _decode_json(raw: bytes, encoding: str = "utf-8") -> object:
    """Декодировать байты до проверки схемы конкретного файла.

    Args:
        raw: Исходные байты манифеста или одной строки JSONL.
        encoding: Кодировка UTF-8. Манифест может содержать BOM.

    Returns:
        Значение JSON произвольного типа для последующей проверки.

    Raises:
        UnicodeDecodeError: Байты недопустимы для указанной кодировки.
        ValueError: Синтаксическая ошибка, дубль ключа или NaN/Infinity.
    """
    return json.loads(
        raw.decode(encoding),
        parse_constant=_reject_constant,
        object_pairs_hook=_unique_object,
    )


def _valid_id(value: object) -> TypeGuard[str]:
    """Проверить тип и границы строки идентификатора.

    Args:
        value: Значение поля из JSON.

    Returns:
        True для непустой строки без пробелов по краям. Сравнение
        с каноническими ID выполняется отдельно.
    """
    return isinstance(value, str) and bool(value) and value == value.strip()


def _read_manifest(
    raw: bytes, report: ValidationReport
) -> dict[str, Document] | None:
    """Выделить канонические записи и ожидаемое покрытие.

    Args:
        raw: Байты манифеста JSON.
        report: Отчёт для объёмов и ошибок схемы.

    Returns:
        Документы по ID. При ошибках отдельных записей вернутся
        принятые документы. Если весь манифест не читается как
        непустой массив, вернётся None.
    """
    # Манифест может иметь BOM после экспорта из внешней системы.
    try:
        records = _decode_json(raw, "utf-8-sig")
    except ValueError as exc:
        report.errors.append(
            Issue("invalid_manifest_json", f"Invalid manifest JSON: {exc}")
        )
        return None
    if not isinstance(records, list) or not records:
        report.errors.append(
            Issue("invalid_manifest", "Manifest must be a nonempty JSON array")
        )
        return None

    # Берём только поля, необходимые для проверки ID и границ страниц.
    documents: dict[str, Document] = {}
    for index, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            report.errors.append(Issue(
                "invalid_document",
                f"Manifest item {index}: expected an object",
            ))
            continue
        doc_id = record.get("doc_id")
        pages_count = record.get("pages_count")
        if (
            not _valid_id(doc_id)
            or type(pages_count) is not int
            or pages_count < 1
        ):
            report.errors.append(Issue(
                "invalid_document",
                f"Manifest item {index}: expected a nonempty doc_id and "
                "positive integer pages_count",
            ))
            continue
        if doc_id in documents:
            report.errors.append(Issue(
                "duplicate_document",
                f"Repeated manifest doc_id: {doc_id}",
                doc_id=doc_id,
            ))
            continue
        documents[doc_id] = Document(doc_id, pages_count)
    # Выводим объём из принятых записей манифеста, в том числе в тестах.
    report.expected_documents = len(documents)
    report.expected_pages = sum(doc.pages_count for doc in documents.values())
    return documents


def _check_text(
    page: Page, line: int, threshold: int, report: ValidationReport
) -> None:
    """Оценить качество текста, сохраняя исходную страницу.

    Args:
        page: Страница с успешно проверенным ключом и строкой текста.
        line: Физическая строка JSONL для трассировки.
        threshold: Нижняя граница числа непробельных символов.
        report: Отчёт для предупреждений о качестве текста.
    """
    text = page.text
    # Пробельные символы не увеличивают полезный объём текста.
    length = sum(not char.isspace() for char in text)
    key = (line, page.doc_id, page.page_num)
    if length == 0:
        report.warnings.append(
            Issue("empty_text", "Page has no non-whitespace text", *key)
        )
    elif length < threshold:
        report.warnings.append(Issue(
            "short_text",
            f"Page has {length} non-whitespace characters "
            f"(threshold: {threshold})",
            *key,
        ))
    # Табуляция и переводы строк допустимы в тексте инструкций.
    if any(
        unicodedata.category(char) == "Cc" and char not in "\t\n\r"
        for char in text
    ):
        report.warnings.append(Issue(
            "control_characters", "Page contains control characters", *key
        ))


def _read_pages(
    raw: bytes,
    documents: dict[str, Document] | None,
    short_text_threshold: int,
    report: ValidationReport,
) -> tuple[Page, ...]:
    """Проверить записи JSONL и покрытие манифеста.

    Args:
        raw: Байты всего постраничного JSONL.
        documents: Документы по ID или None при нечитаемом манифесте.
        short_text_threshold: Граница для предупреждений о коротком
            непустом тексте.
        report: Отчёт для счётчиков, пропусков и находок.

    Returns:
        Уникальные принятые страницы в порядке входных строк. При
        нечитаемом манифесте проверяются синтаксис и поля, а страницы
        не принимаются, так как канонические ключи неизвестны.
    """
    pages = []
    seen: dict[str, set[int]] = {}
    # Разбираем строки независимо, сохраняя их номера для отчёта.
    for line, row in enumerate(io.BytesIO(raw), start=1):
        try:
            record = _decode_json(row)
        except ValueError as exc:
            report.errors.append(Issue(
                "invalid_jsonl", f"Invalid JSONL at line {line}: {exc}", line
            ))
            continue
        # Сначала проверяем формат записи, включая случай без манифеста.
        if (
            not isinstance(record, dict)
            or not _valid_id(record.get("doc_id"))
            or not isinstance(record.get("text"), str)
        ):
            report.errors.append(Issue(
                "invalid_page",
                f"JSONL line {line}: expected an object with doc_id "
                "and text strings",
                line,
            ))
            continue
        doc_id = record["doc_id"]
        page_num = record.get("page_num")
        # Строгая проверка типа исключает bool, который наследует int.
        if type(page_num) is not int or page_num < 1:
            report.errors.append(Issue(
                "invalid_page_num",
                f"JSONL line {line}: page_num must be a positive integer",
                line,
                doc_id,
            ))
            continue
        page_id = record.get("page_id")
        if page_id is not None and not _valid_id(page_id):
            report.errors.append(Issue(
                "invalid_page_id",
                f"JSONL line {line}: invalid page_id",
                line,
                doc_id,
                page_num,
            ))
            continue
        # Границы и принадлежность страницы известны только из манифеста.
        if documents is None:
            continue
        if doc_id not in documents:
            report.errors.append(Issue(
                "unknown_doc_id",
                f"Unknown doc_id: {doc_id!r}",
                line,
                doc_id,
                page_num,
            ))
            continue
        upper = documents[doc_id].pages_count
        if page_num > upper:
            report.errors.append(Issue(
                "invalid_page_num",
                f"Page {page_num} exceeds {doc_id}'s {upper} pages",
                line,
                doc_id,
                page_num,
            ))
            continue
        # Одинаковый номер в разных PDF допустим. Дубль ищем внутри PDF.
        numbers = seen.setdefault(doc_id, set())
        if page_num in numbers:
            report.errors.append(Issue(
                "duplicate_page",
                f"Repeated page ({doc_id}, {page_num})",
                line,
                doc_id,
                page_num,
            ))
            continue
        numbers.add(page_num)
        page = Page(doc_id, page_num, record["text"], page_id)
        pages.append(page)
        _check_text(page, line, short_text_threshold, report)

    # Сравниваем множества физических номеров, чтобы увидеть пробелы.
    report.actual_documents = len(seen)
    report.actual_pages = len(pages)
    if documents is not None:
        for doc_id, doc in documents.items():
            missing = set(range(1, doc.pages_count + 1)).difference(
                seen.get(doc_id, ())
            )
            if missing:
                report.missing_pages[doc_id] = tuple(sorted(missing))
        if report.missing_pages:
            missing_count = sum(map(len, report.missing_pages.values()))
            report.errors.append(Issue(
                "incomplete_corpus",
                f"Missing {missing_count} pages across "
                f"{len(report.missing_pages)} documents",
            ))
    return tuple(pages)


def load_corpus(
    manifest_path: str | Path,
    pages_path: str | Path,
    *,
    diagnostic: bool = False,
    short_text_threshold: int = 100,
) -> Corpus:
    """Загрузить корпус из явных путей и проверить его полноту.

    Args:
        manifest_path: Путь к JSON-манифесту.
        pages_path: Путь к постраничному JSONL.
        diagnostic: Вернуть отчёт и допустимые страницы при ошибках
            вместо исключения. В обоих режимах ID сверяются точно.
        short_text_threshold: Порог непробельных символов для короткой
            непустой страницы. Ноль отключает это предупреждение.

    Returns:
        Документы, принятые страницы и отчёт. Пустые страницы сохраняются.
        В диагностическом режиме готовность к эксперименту всегда False.

    Raises:
        ValueError: Порог не является неотрицательным целым числом.
        CorpusValidationError: Строгая проверка выявила ошибки входов.
    """
    if type(short_text_threshold) is not int or short_text_threshold < 0:
        raise ValueError("short_text_threshold must be a nonnegative integer")
    # Накапливаем находки обоих входов до решения о строгой загрузке.
    report = ValidationReport(diagnostic)
    manifest_raw = _read_bytes(Path(manifest_path), "manifest", report)
    pages_raw = _read_bytes(Path(pages_path), "pages", report)
    documents = (
        None if manifest_raw is None else _read_manifest(manifest_raw, report)
    )
    pages = () if pages_raw is None else _read_pages(
        pages_raw, documents, short_text_threshold, report
    )
    # У обоих режимов общие проверки. Различается обработка ошибок.
    if report.errors and not diagnostic:
        raise CorpusValidationError(report)
    return Corpus(documents or {}, pages, report)


type PageKey = tuple[str, int]


def _validate_page_key(key: PageKey) -> None:
    """Проверить формат пары документа и физического номера страницы.

    Args:
        key: Ключ страницы. Каноничность ID относительно манифеста
            проверяется при подготовке входных данных.

    Raises:
        ValueError: Ключ не является парой с непустым строковым ID
            и положительным целочисленным номером страницы.
    """
    # bool и float могут сравниваться равными целому. Проверка
    # типа исключает совпадение True или 1.0 с физической страницей 1.
    if (
        not isinstance(key, tuple)
        or len(key) != 2
        or not isinstance(key[0], str)
        or not key[0]
        or key[0] != key[0].strip()
        or type(key[1]) is not int
        or key[1] < 1
    ):
        raise ValueError(f"Некорректный ключ страницы: {key!r}")
