"""Компоненты лексического поиска по физическим страницам PDF.

Загрузчик или тест передаёт готовые записи Page. Общая подготовка
страниц и сортировка используются BM25 и TF-IDF. Здесь реализован
BM25Retriever, а TF-IDF находится в модуле tfidf_retrieval.
LexicalRetriever задаёт контракт поиска для компонента оценки.
"""

import math
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Protocol

from rank_bm25 import BM25Okapi

from yearproj.corpus.corpus_loader import Page


def tokenize(text: str) -> list[str]:
    """Выделить последовательности Unicode-символов слова.

    Одинаковое правило действует на страницах и в запросах.
    Словоформы и слова на разных языках совпадают только лексически.
    F.49 разделяется на f и 49, F49 остаётся f49, а дефис делит
    составной термин. OCR и написание технических кодов сохраняются
    в исходном тексте страницы.

    Args:
        text: Текст страницы или поискового запроса.

    Returns:
        Токены в нижнем регистре с исходным порядком и повторами.
    """
    # Регулярное выражение сохраняет числа и работает с кириллицей.
    return re.findall(r"\w+", text.lower())


@dataclass(frozen=True)
class SearchResult:
    """Страница с оценкой модели и позицией в выдаче.

    Attributes:
        doc_id: Канонический идентификатор документа.
        page_num: Физический номер страницы, начиная с 1.
        page_id: Дополнительная метка исходной страницы, если она есть.
        text: Исходный текст страницы целиком.
        score: Числовая оценка текущей поисковой модели.
        rank: Позиция после фильтрации и сортировки, начиная с 1.
    """

    doc_id: str
    page_num: int
    page_id: str | None
    text: str
    score: float
    rank: int


class LexicalRetriever(Protocol):
    """Контракт поиска, общий для BM25 и TF-IDF.

    Оценке качества достаточно метода search. Выбор реализации,
    индексация и подготовка страниц происходят вне оценки.
    """

    def search(
        self, query: str, top_k: int = 10, doc_id: str | None = None
    ) -> list[SearchResult]:
        """Ранжировать доступные страницы по запросу.

        Args:
            query: Исходный вопрос или поисковая фраза.
            top_k: Максимальное число результатов, целое от 1.
            doc_id: Точный ID известного документа или None для
                глобального поиска.

        Returns:
            До top_k результатов с уникальными ключами страниц.
            При отсутствии общих токенов с кандидатами выдача пуста.
            Равные оценки упорядочены по номеру MAN ID и страницы.

        Raises:
            ValueError: Указан неизвестный doc_id или неверный top_k.
        """
        ...


@dataclass(frozen=True)
class _LexicalCorpus:
    """Общее представление страниц и фильтров для лексических индексов.

    Attributes:
        pages: Токенизируемые страницы в порядке строк индекса.
        document_ids: ID всех входных документов, включая документы
            без токенизируемых страниц.
        excluded_page_count: Число входных страниц без токенов.
    """

    pages: tuple[Page, ...]
    document_ids: frozenset[str]
    excluded_page_count: int

    def candidates(
        self, top_k: int, doc_id: str | None, allowed_docs: frozenset[str] | None = None,
    ) -> list[int]:
        """Проверить аргументы и получить номера строк для поиска.

        Args:
            top_k: Положительный целочисленный лимит результатов.
            doc_id: Точный ID документа или None для глобального поиска.
            allowed_docs: Явно выбранные документы или None без ограничения.

        Returns:
            Индексы допустимых строк в глобальном представлении.

        Raises:
            ValueError: Некорректный лимит или неизвестный ID.
        """
        # Проверяем аргументы даже для запроса, который даст пустую
        # выдачу. bool не является допустимым лимитом.
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k должен быть положительным целым числом")
        if doc_id is not None and doc_id not in self.document_ids:
            raise ValueError(f"Неизвестный doc_id: {doc_id!r}")
        if allowed_docs is not None and not allowed_docs <= self.document_ids:
            raise ValueError("Фильтр содержит неизвестные документы")

        # Фильтр выбирает строки уже построенного глобального индекса.
        return [
            index
            for index, page in enumerate(self.pages)
            if (doc_id is None or page.doc_id == doc_id)
            and (allowed_docs is None or page.doc_id in allowed_docs)
        ]


def _prepare_corpus(
    pages: Iterable[Page],
    tokenizer: Callable[[str], list[str]] = tokenize,
) -> tuple[_LexicalCorpus, list[list[str]]]:
    """Проверить страницы и токенизировать общий набор для индексации.

    Args:
        pages: Страницы из загрузчика или синтетического корпуса.
        tokenizer: Одинаковая предобработка страниц и запросов.

    Returns:
        Корпус с метаданными и список токенов для построения индекса.
        Порядок списка совпадает с порядком индексируемых страниц.

    Raises:
        ValueError: Повторный ключ, неканонический ID или пустой словарь.
    """
    document_ids: set[str] = set()
    seen: set[tuple[str, int]] = set()
    indexed_pages: list[Page] = []
    tokenized_pages: list[list[str]] = []
    for page in pages:
        # Числовой MAN ID нужен для общей сортировки при равных оценках.
        if not re.fullmatch(r"MAN-[1-9][0-9]*", page.doc_id):
            raise ValueError(f"Неканонический doc_id: {page.doc_id!r}")
        key = (page.doc_id, page.page_num)
        if key in seen:
            raise ValueError(f"Повторный ключ страницы: {key!r}")
        seen.add(key)
        document_ids.add(page.doc_id)

        # Документ остаётся известным даже без страниц в индексе.
        tokens = tokenizer(page.text)
        if tokens:
            indexed_pages.append(page)
            tokenized_pages.append(tokens)

    excluded_page_count = len(seen) - len(indexed_pages)
    # При пустом словаре ни одна модель не может построить индекс.
    if not tokenized_pages:
        raise ValueError(
            "Корпус не содержит токенизируемых страниц "
            f"(исключено страниц: {excluded_page_count})"
        )

    corpus = _LexicalCorpus(
        tuple(indexed_pages), frozenset(document_ids), excluded_page_count
    )
    return corpus, tokenized_pages


def _rank_pages(
    scored_pages: Iterable[tuple[Page, float]], top_k: int
) -> list[SearchResult]:
    """Сформировать детерминированную выдачу по оценкам модели.

    Args:
        scored_pages: Допустимые уникальные страницы и их оценки.
        top_k: Проверенный положительный лимит результатов.

    Returns:
        Результаты с рангом от 1. При равенстве оценок порядок
        задаётся числовым MAN ID, затем физическим номером страницы.
    """
    # Числовой ключ ставит MAN-2 раньше MAN-10 независимо от порядка
    # входных страниц. Знак минус задаёт убывание оценки.
    ordered = sorted(
        scored_pages,
        key=lambda item: (
            -item[1],
            int(item[0].doc_id.removeprefix("MAN-")),
            item[0].page_num,
        ),
    )
    # Копируем поля в результат, сохраняя неизменными записи корпуса.
    return [
        SearchResult(
            doc_id=page.doc_id,
            page_num=page.page_num,
            page_id=page.page_id,
            text=page.text,
            score=score,
            rank=rank,
        )
        for rank, (page, score) in enumerate(ordered[:top_k], start=1)
    ]


def _weighted_query(
    tokens: list[str], factors: Mapping[str, float] | None,
) -> dict[str, float] | None:
    """Сохранить частоты исходных токенов и применить положительные веса.

    Новый токен из факторов добавляется с частотой один. Нулевой вес
    полностью убирает токен. None оставляет исходный путь вычислений.
    """
    if factors is None:
        return None
    if any(not math.isfinite(weight) or weight < 0 for weight in factors.values()):
        raise ValueError("Веса токенов должны быть конечными и неотрицательными")
    counts = Counter(tokens)
    return {
        term: counts.get(term, 1) * factors.get(term, 1.0)
        for term in dict.fromkeys((*counts, *factors))
        if factors.get(term, 1.0) > 0
    }


class BM25Retriever:
    """Построить один глобальный индекс BM25 и переиспользовать его.

    BM25Okapi суммирует вклады токенов запроса. Вклад равен IDF
    токена, умноженной на насыщаемую функцию частоты этого токена
    на странице с поправкой на длину. IDF учитывает число страниц
    с токеном относительно объёма индекса. Поправка на длину
    использует отношение числа токенов страницы к среднему по индексу.

    Исходная IDF равна log((N - df + 0.5) / (df + 0.5)), где N —
    число индексируемых страниц, df — число страниц с токеном.
    Множитель частоты равен f * (k1 + 1) / (f + k1 * L),
    где f — частота на странице и L = 1 - b + b * dl / avgdl.
    dl и avgdl — длина страницы и средняя длина в токенах.

    В rank-bm25 0.2.2 IDF для слишком частых токенов заменяется
    произведением epsilon на среднюю IDF. Если средняя IDF
    отрицательна, такая замена тоже может быть отрицательной.
    Значение score служит для ранжирования и не является вероятностью.

    Attributes:
        excluded_page_count: Число входных страниц без токенов.
            Эти страницы остаются в корпусе и могут быть эталонными
            страницами при будущей оценке.
    """

    def __init__(
        self,
        pages: Iterable[Page],
        *,
        k1: float = 1.5,
        b: float = 0.75,
        epsilon: float = 0.25,
        tokenizer: Callable[[str], list[str]] = tokenize,
    ) -> None:
        """Построить глобальную статистику по токенизируемым страницам.

        Args:
            pages: Страницы с уникальной парой doc_id и page_num.
            k1: Положительный параметр насыщения частоты термина.
                Чем больше k1, тем медленнее насыщается множитель.
            b: Вес поправки на длину от 0 до 1. При 0 длина игнорируется,
                при 1 полностью учитывается отношение к средней длине.
            epsilon: Неотрицательный множитель средней IDF для замены
                отрицательных исходных IDF частых токенов.
            tokenizer: Стандартная или явно включённая предобработка.

        Raises:
            ValueError: Параметры вне допустимых диапазонов, повторный
                ключ страницы, неканонический MAN ID или отсутствие
                токенизируемых страниц, в том числе при пустом корпусе.
        """
        # Положительный k1 сохраняет ненулевой знаменатель у страниц
        # без искомого термина. b задаёт вес, epsilon — множитель.
        if not math.isfinite(k1) or k1 <= 0:
            raise ValueError("k1 должен быть конечным числом больше нуля")
        if not 0 <= b <= 1:
            raise ValueError("b должен быть в диапазоне [0, 1]")
        if not math.isfinite(epsilon) or epsilon < 0:
            raise ValueError("epsilon должен быть конечным числом от нуля")

        # Общий отбор страниц оставляет статистику BM25 без изменений.
        self._tokenizer = tokenizer
        self._corpus, tokenized_pages = _prepare_corpus(pages, tokenizer)
        self.excluded_page_count = self._corpus.excluded_page_count
        self._index = BM25Okapi(tokenized_pages, k1=k1, b=b, epsilon=epsilon)

    def search(
        self, query: str, top_k: int = 10, doc_id: str | None = None, *,
        allowed_docs: frozenset[str] | None = None,
        term_weights: Mapping[str, float] | None = None,
    ) -> list[SearchResult]:
        """Найти страницы по глобальному индексу BM25.

        Args:
            query: Исходный запрос. Порядок и повторы токенов
                передаются в BM25Okapi.
            top_k: Максимальное число результатов, целое от 1.
            doc_id: Точный ID известного документа или None для
                глобального поиска.
            allowed_docs: Множество документов для фильтра по метаданным.
            term_weights: Веса встреченных и явно добавленных токенов.

        Returns:
            Результаты по убыванию оценки BM25, включая нулевые
            и отрицательные оценки. Если ни один кандидат не
            содержит токенов запроса, выдача пуста.

        Raises:
            ValueError: Некорректный top_k или неизвестный doc_id.
        """
        # Фильтр ограничивает выдачу, а BM25 использует глобальный IDF.
        candidates = self._corpus.candidates(top_k, doc_id, allowed_docs)
        query_tokens = self._tokenizer(query)
        weights = _weighted_query(query_tokens, term_weights)
        query_terms = set(query_tokens) if weights is None else weights.keys()
        # doc_freqs 0.2.2 хранит словарь частот для каждой страницы.
        # Проверяем сами токены: наличие совпадения не зависит от знака
        # его IDF. При пустом запросе все пересечения тоже пусты.
        if not any(
            not query_terms.isdisjoint(self._index.doc_freqs[index])
            for index in candidates
        ):
            return []

        # Библиотека суммирует вклады каждого токена запроса.
        # Страница без совпадений с нулевой оценкой может обойти
        # страницу с отрицательной оценкой. Сохраняем этот порядок.
        if weights is None:
            scores = self._index.get_scores(query_tokens)
        else:
            scores = sum(weight * self._index.get_scores([term]) for term, weight in weights.items())
        return _rank_pages(
            (
                (self._corpus.pages[index], float(scores[index]))
                for index in candidates
            ),
            top_k,
        )
