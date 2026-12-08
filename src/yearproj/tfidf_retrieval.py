"""Поиск по физическим страницам PDF с TF-IDF и косинусной близостью.

Модуль получает записи Page от загрузчика или от теста. Общие
токенизация, отбор страниц и ранжирование находятся в
lexical_retrieval. TfidfRetriever строит один разреженный индекс
и соблюдает LexicalRetriever, через который можно вызывать обе
лексические модели из одного компонента оценки.
"""

from collections.abc import Iterable

from sklearn.feature_extraction.text import TfidfVectorizer

from .corpus_loader import Page
from .lexical_retrieval import (
    SearchResult,
    _prepare_corpus,
    _rank_pages,
    tokenize,
)


class TfidfRetriever:
    """Поиск по глобальным L2-нормированным TF-IDF векторам.

    Каждая координата до нормализации равна tf(t, d) * idf(t),
    где tf — число вхождений токена в странице или запросе, а
    idf(t) = log((1 + N) / (1 + df(t))) + 1. N — число страниц
    в индексе, df(t) — число индексируемых страниц с токеном.
    Используются униграммы, min_df=1, сглаженный IDF и линейная TF.
    Деление на евклидову норму даёт единичную длину ненулевого
    вектора. Поэтому его скалярное произведение с нормированным
    запросом равно косинусной близости.

    Attributes:
        excluded_page_count: Число страниц без токенов. Такие страницы
            остаются в исходном корпусе для будущей оценки.
    """

    def __init__(self, pages: Iterable[Page]) -> None:
        """Обучить векторизатор на всех индексируемых страницах.

        Args:
            pages: Страницы с каноническими ID и уникальными ключами.

        Raises:
            ValueError: Неканонический ID, повторная страница или
                отсутствие токенизируемых страниц.
        """
        self._corpus, tokenized_pages = _prepare_corpus(pages)
        self.excluded_page_count = self._corpus.excluded_page_count
        # Общий tokenize уже задал границы и регистр токенов. Пробел
        # здесь только разделитель сериализованных токенов для sklearn.
        self._vectorizer = TfidfVectorizer(
            analyzer="word",
            tokenizer=str.split,
            token_pattern=None,
            lowercase=False,
            ngram_range=(1, 1),
            min_df=1,
            binary=False,
            use_idf=True,
            smooth_idf=True,
            sublinear_tf=False,
            norm="l2",
        )
        # fit_transform фиксирует словарь и глобальный IDF, а матрица
        # сохраняется в CSR для выбора строк и разреженного умножения.
        documents = (" ".join(tokens) for tokens in tokenized_pages)
        self._matrix = self._vectorizer.fit_transform(documents).tocsr()

    def search(
        self, query: str, top_k: int = 10, doc_id: str | None = None
    ) -> list[SearchResult]:
        """Ранжировать кандидатов по косинусной близости.

        Args:
            query: Исходный запрос, токенизируемый как страницы.
            top_k: Максимальное число результатов, целое от 1.
            doc_id: Точный известный ID или None для глобального поиска.

        Returns:
            Ранжированные страницы либо пустой список при отсутствии
            общих токенов. При наличии пересечения в выдачу могут войти
            кандидаты с нулевой близостью по общему контракту.

        Raises:
            ValueError: Указан неизвестный doc_id или неверный top_k.
        """
        candidates = self._corpus.candidates(top_k, doc_id)
        if not candidates:
            return []

        # Запрос использует словарь и IDF корпуса. Нулевой вектор
        # означает пустой запрос или отсутствие токенов словаря.
        query_vector = self._vectorizer.transform(
            [" ".join(tokenize(query))]
        )
        if query_vector.nnz == 0:
            return []

        # Фильтрация выбирает строки CSR. Положительные веса TF-IDF
        # гарантируют, что нулевое произведение всех кандидатов
        # означает отсутствие общих токенов в выбранном документе.
        similarities = self._matrix[candidates] @ query_vector.T
        if similarities.nnz == 0:
            return []

        # Преобразуем только один столбец оценок для сортировки,
        # а матрица страниц по словарю остаётся разреженной.
        scores = similarities.toarray().ravel()
        return _rank_pages(
            (
                (self._corpus.pages[index], float(score))
                for index, score in zip(candidates, scores, strict=True)
            ),
            top_k,
        )
