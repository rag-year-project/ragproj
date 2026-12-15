"""Метрики ранжирования по физическим страницам PDF.

Модуль принимает готовую выдачу в порядке рангов и эталонные ключи
страниц. Вычисления не зависят от формата хранения, модели поиска
или её оценок. Код запуска эксперимента передаёт сюда пары
(doc_id, page_num) из любого ретривера и подтверждённой разметки.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from math import fsum

type PageKey = tuple[str, int]

_RECALL_CUTOFFS = (1, 5, 10)
_RR_CUTOFF = 10


@dataclass(frozen=True)
class QuestionMetrics:
    """Значения метрик для одного вопроса с непустым эталоном.

    Attributes:
        recall_at_1: Доля эталонных страниц, найденных в top-1.
        recall_at_5: Доля эталонных страниц, найденных в top-5.
        recall_at_10: Доля эталонных страниц, найденных в top-10.
        reciprocal_rank_at_10: Обратный ранг первого совпадения в top-10.
    """

    recall_at_1: float
    recall_at_5: float
    recall_at_10: float
    reciprocal_rank_at_10: float


@dataclass(frozen=True)
class RetrievalSummary:
    """Макросредние и явные знаменатели по набору вопросов.

    Attributes:
        evaluated_questions: Число оценённых вопросов, включая промахи.
        unjudged_questions: Число вопросов без эталонной разметки.
        recall_at_1: Средний Recall@1 или None без оценённых вопросов.
        recall_at_5: Средний Recall@5 или None без оценённых вопросов.
        recall_at_10: Средний Recall@10 или None без оценённых вопросов.
        mrr_at_10: Средний RR@10 или None без оценённых вопросов.
    """

    evaluated_questions: int
    unjudged_questions: int
    recall_at_1: float | None
    recall_at_5: float | None
    recall_at_10: float | None
    mrr_at_10: float | None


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


def evaluate_question(
    ranked_pages: Iterable[PageKey],
    relevant_pages: Iterable[PageKey] | None,
) -> QuestionMetrics | None:
    """Посчитать Recall@1/5/10 и RR@10 для вопроса.

    Пусть R — множество уникальных эталонных ключей, а T_k — первые
    k ключей выдачи. Recall@k = |R ∩ T_k| / |R|. RR@10 = 1/r, где
    r — ранг первого совпадения, если r <= 10. При промахе RR равен
    нулю. Короткая выдача учитывается как есть, с тем же знаменателем
    |R|. Пустая выдача для размеченного вопроса даёт четыре нуля.

    Args:
        ranked_pages: Ключи результатов в исходном порядке рангов.
        relevant_pages: Эталонные ключи. Повторы считаются одной
            страницей. None или пустая коллекция означают, что
            вопрос нельзя оценить по данному протоколу.

    Returns:
        Метрики вопроса или None, если эталон пуст или отсутствует.
        Для пропущенного вопроса выдача не читается.

    Raises:
        ValueError: Некорректный ключ или дубль в выдаче размеченного
            вопроса, в том числе за пределами top-10. Удаление дублей
            сдвинуло бы исходные ранги, поэтому вход отклоняется.
    """
    relevant: set[PageKey] = set()
    if relevant_pages is not None:
        for key in relevant_pages:
            _validate_page_key(key)
            relevant.add(key)
    if not relevant:
        return None

    # Ранги определяет порядок выдачи. Проверяем уникальность по
    # всей выдаче, но метрики используют совпадения только до top-10.
    seen: set[PageKey] = set()
    matching_ranks: list[int] = []
    max_cutoff = max(_RECALL_CUTOFFS[-1], _RR_CUTOFF)
    for rank, key in enumerate(ranked_pages, start=1):
        _validate_page_key(key)
        if key in seen:
            raise ValueError(f"Повторный результат на ранге {rank}: {key!r}")
        seen.add(key)
        if rank <= max_cutoff and key in relevant:
            matching_ranks.append(rank)

    # Каждый релевантный ключ может дать не более одного совпадения.
    recall_1, recall_5, recall_10 = (
        sum(rank <= k for rank in matching_ranks) / len(relevant)
        for k in _RECALL_CUTOFFS
    )
    first_rank = matching_ranks[0] if matching_ranks else None
    rr_10 = (
        1 / first_rank
        if first_rank is not None and first_rank <= _RR_CUTOFF
        else 0.0
    )
    return QuestionMetrics(recall_1, recall_5, recall_10, rr_10)


def aggregate_metrics(
    questions: Iterable[QuestionMetrics | None],
) -> RetrievalSummary:
    """Усреднить метрики по оценённым вопросам.

    Args:
        questions: Метрики отдельных вопросов. None обозначает вопрос
            без эталонной разметки.

    Returns:
        Макросредние Recall@1/5/10 и MRR@10. У всех вопросов с эталоном
        равный вес, включая вопросы с промахами. Вопросы без эталона
        подсчитываются отдельно и исключаются из знаменателя. Если
        оценённых вопросов нет, все четыре средних равны None.
    """
    evaluated: list[QuestionMetrics] = []
    unjudged_count = 0
    for question in questions:
        if question is None:
            unjudged_count += 1
        else:
            evaluated.append(question)

    # Случай без оценённых вопросов отличается от набора промахов.
    count = len(evaluated)
    if not count:
        return RetrievalSummary(0, unjudged_count, None, None, None, None)

    return RetrievalSummary(
        evaluated_questions=count,
        unjudged_questions=unjudged_count,
        recall_at_1=fsum(row.recall_at_1 for row in evaluated) / count,
        recall_at_5=fsum(row.recall_at_5 for row in evaluated) / count,
        recall_at_10=fsum(row.recall_at_10 for row in evaluated) / count,
        mrr_at_10=fsum(row.reciprocal_rank_at_10 for row in evaluated) / count,
    )
