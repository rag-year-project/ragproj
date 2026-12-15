"""Загрузка CSV-бенчмарка и сверка его ключей с корпусом.

Вопросы и утверждённые эталоны хранятся отдельно от индексов.
Предварительные номера страниц сохраняются для ревью, а в метрики
передаются только страницы из строк со статусом confirmed.
"""

import csv
import hashlib
import io
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from yearproj.corpus.corpus_loader import Document

from .retrieval_metrics import PageKey

type AnnotationStatus = Literal["unverified", "confirmed", "unanswerable"]

_REQUIRED_COLUMNS = frozenset({"q_id", "question", "doc_id"})
_STATUSES = frozenset({"unverified", "confirmed", "unanswerable"})


@dataclass(frozen=True)
class BenchmarkQuestion:
    """Вопрос, связанный с конкретной инструкцией.

    Attributes:
        q_id: Уникальный идентификатор вопроса в CSV.
        question: Исходный текст запроса.
        doc_id: Канонический ID инструкции, к которой относится вопрос.
        target_pages: Физические номера страниц в этой инструкции.
        annotation_status: Статус проверки разметки человеком.
    """

    q_id: str
    question: str
    doc_id: str
    target_pages: tuple[int, ...]
    annotation_status: AnnotationStatus

    @property
    def relevant_pages(self) -> tuple[PageKey, ...] | None:
        """Вернуть подтверждённые ключи или None для неоценимого вопроса."""
        if self.annotation_status != "confirmed":
            return None
        return tuple((self.doc_id, page) for page in self.target_pages)


@dataclass(frozen=True)
class Benchmark:
    """Список вопросов в порядке CSV и хеш прочитанных байтов.

    Attributes:
        questions: Проверенные строки с исходными идентификаторами.
        sha256: SHA-256 CSV, из которого загружены вопросы.
    """

    questions: tuple[BenchmarkQuestion, ...]
    sha256: str


def _parse_pages(row: Mapping[str, str], page_count: int) -> tuple[int, ...]:
    """Разобрать одну или несколько физических страниц.

    Args:
        row: Поля CSV. target_page и target_pages взаимоисключающие.
        page_count: Число физических страниц в инструкции.

    Returns:
        Уникальные номера, указанные в строке, в исходном порядке.

    Raises:
        ValueError: Неверный синтаксис, дубль или номер за пределами PDF.
    """
    single = row.get("target_page", "").strip()
    multiple = row.get("target_pages", "").strip()
    if single and multiple:
        raise ValueError("Заполните только target_page или target_pages")

    # Массив JSON сохраняет ссылку на несколько страниц в одной строке.
    pages: object = []
    if single:
        if not re.fullmatch(r"[0-9]+", single):
            raise ValueError("target_page должен быть целым номером страницы")
        pages = [int(single)]
    elif multiple:
        try:
            pages = json.loads(multiple)
        except json.JSONDecodeError as exc:
            raise ValueError("target_pages должен быть массивом JSON") from exc

    # bool нельзя считать номером страницы, хотя он наследуется от int.
    if not isinstance(pages, list) or any(
        type(page) is not int or not 1 <= page <= page_count for page in pages
    ):
        raise ValueError(f"Ожидаются целые номера страниц от 1 до {page_count}")
    if len(set(pages)) != len(pages):
        raise ValueError("Номера эталонных страниц повторяются")
    return tuple(pages)


def _parse_question(
    row: Mapping[str, str], documents: Mapping[str, Document]
) -> BenchmarkQuestion:
    """Проверить ID, исходный вопрос и статус эталона в одной строке.

    Args:
        row: Строка с обязательными полями бенчмарка.
        documents: Канонические документы строгого загрузчика корпуса.

    Returns:
        Вопрос с проверенными ссылками на документ и страницы.

    Raises:
        ValueError: Неверные поля или непоследовательная разметка.
    """
    q_id, question, doc_id = row["q_id"], row["question"], row["doc_id"]
    if not q_id or q_id.strip() != q_id:
        raise ValueError("Требуется непустой q_id без краевых пробелов")
    if not question.strip():
        raise ValueError("Вопрос не может быть пустым")
    if doc_id not in documents:
        raise ValueError(f"Неизвестный канонический doc_id: {doc_id!r}")

    # Старый шаблон без статуса читается как черновик разметки.
    status = row.get("annotation_status", "").strip() or "unverified"
    if status not in _STATUSES:
        raise ValueError(f"Неизвестный annotation_status: {status!r}")
    pages = _parse_pages(row, documents[doc_id].pages_count)
    if status == "confirmed" and not pages:
        raise ValueError("Для confirmed нужны физические страницы")
    if status == "unanswerable" and pages:
        raise ValueError("Статус unanswerable несовместим с эталоном страниц")
    return BenchmarkQuestion(
        q_id, question, doc_id, pages, cast(AnnotationStatus, status)
    )


def load_benchmark(
    path: str | Path, documents: Mapping[str, Document]
) -> Benchmark:
    """Загрузить UTF-8 CSV и проверить ссылки на физические страницы.

    Args:
        path: CSV с колонками q_id, question, doc_id и необязательными
            target_page, target_pages, annotation_status.
        documents: Документы из манифеста, загруженного для опыта.

    Returns:
        Бенчмарк с вопросами и хешем CSV.

    Raises:
        OSError: CSV недоступен.
        ValueError: Некорректный CSV, повтор q_id или неверная разметка.
    """
    raw = Path(path).read_bytes()
    reader = csv.DictReader(
        io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True
    )
    questions: list[BenchmarkQuestion] = []
    seen: set[str] = set()
    try:
        header = reader.fieldnames or []
        if not _REQUIRED_COLUMNS <= set(header) or len(set(header)) != len(header):
            raise ValueError("CSV должен содержать уникальные q_id, question, doc_id")
        for row in reader:
            # DictReader обозначает лишние или пропущенные поля значением None.
            try:
                if None in row or None in row.values():
                    raise ValueError("Число полей не совпадает с заголовком")
                question = _parse_question(row, documents)
                if question.q_id in seen:
                    raise ValueError(f"Повтор q_id: {question.q_id!r}")
            except ValueError as exc:
                raise ValueError(f"Строка CSV {reader.line_num}: {exc}") from exc
            seen.add(question.q_id)
            questions.append(question)
    except csv.Error as exc:
        raise ValueError(f"Ошибка CSV на строке {reader.line_num}: {exc}") from exc
    return Benchmark(tuple(questions), hashlib.sha256(raw).hexdigest())
