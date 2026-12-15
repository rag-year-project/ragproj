"""Поиск по физическим страницам PDF с TF-IDF и косинусной близостью.

Модуль получает записи Page от загрузчика или от теста. Общие
токенизация, отбор страниц и ранжирование находятся в
lexical_retrieval. TfidfRetriever строит один разреженный индекс
и соблюдает LexicalRetriever, через который можно вызывать обе
лексические модели из одного компонента оценки.
"""

import math
from collections import Counter
from collections.abc import Callable, Iterable, Mapping

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from yearproj.corpus.corpus_loader import Page

from .lexical_retrieval import (
    SearchResult,
    _prepare_corpus,
    _rank_pages,
    _weighted_query,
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

    def __init__(
        self, pages: Iterable[Page], *, tokenizer: Callable[[str], list[str]] = tokenize,
        sublinear_tf: bool = False,
    ) -> None:
        """Обучить векторизатор на всех индексируемых страницах.

        Args:
            pages: Страницы с каноническими ID и уникальными ключами.
            tokenizer: Стандартная или явно включённая предобработка.
            sublinear_tf: Использовать 1 + ln(tf) вместо линейной частоты.

        Raises:
            ValueError: Неканонический ID, повторная страница или
                отсутствие токенизируемых страниц.
        """
        self._tokenizer = tokenizer
        self._sublinear_tf = sublinear_tf
        self._corpus, tokenized_pages = _prepare_corpus(pages, tokenizer)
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
            sublinear_tf=sublinear_tf,
            norm="l2",
        )
        # fit_transform фиксирует словарь и глобальный IDF, а матрица
        # сохраняется в CSR для выбора строк и разреженного умножения.
        documents = (" ".join(tokens) for tokens in tokenized_pages)
        self._matrix = self._vectorizer.fit_transform(documents).tocsr()
        self._features = self._vectorizer.get_feature_names_out()

    def search(
        self, query: str, top_k: int = 10, doc_id: str | None = None, *,
        allowed_docs: frozenset[str] | None = None,
        term_weights: Mapping[str, float] | None = None,
    ) -> list[SearchResult]:
        """Ранжировать кандидатов по косинусной близости.

        Args:
            query: Исходный запрос, токенизируемый как страницы.
            top_k: Максимальное число результатов, целое от 1.
            doc_id: Точный известный ID или None для глобального поиска.
            allowed_docs: Множество документов для фильтра по метаданным.
            term_weights: Веса токенов в запросе, включая явные дополнения.

        Returns:
            Ранжированные страницы либо пустой список при отсутствии
            общих токенов. При наличии пересечения в выдачу могут войти
            кандидаты с нулевой близостью по общему контракту.

        Raises:
            ValueError: Указан неизвестный doc_id или неверный top_k.
        """
        candidates = self._corpus.candidates(top_k, doc_id, allowed_docs)
        if not candidates:
            return []

        # Запрос использует словарь и IDF корпуса. Нулевой вектор
        # означает пустой запрос или отсутствие токенов словаря.
        tokens = self._tokenizer(query)
        weights = _weighted_query(tokens, term_weights)
        query_vector = self._vectorizer.transform([" ".join(tokens if weights is None else weights)])
        if weights is not None:
            # Вектор содержит по одному вхождению. Домножаем координаты
            # на эффективную TF и возвращаем единичную норму запроса.
            counts = Counter(tokens)
            for offset, column in enumerate(query_vector.indices):
                term = self._features[column]
                weight = weights[term]
                if self._sublinear_tf:
                    count = counts.get(term, 1)
                    weight *= (1.0 + math.log(count)) / count
                query_vector.data[offset] *= weight
            query_vector = normalize(query_vector, copy=False)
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
