"""Оценка готовых выдач по физическим страницам и группам доказательств."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import ceil, log2
from statistics import mean, median

from yearproj.retrieval.retrieval_contract import RankedHit, unique_pages

from .retrieval_metrics import PageKey, _validate_page_key, evaluate_question

PAGE_CUTOFFS = (1, 3, 5, 10, 20, 50, 100)
DOCUMENT_CUTOFFS = (1, 3, 5, 10)
JUDGMENT_STATES = {"confirmed", "proposed", "unknown", "rejected"}


@dataclass(frozen=True)
class PageJudgment:
    """Степень 0–3 и происхождение суждения; None означает неизвестность."""

    key: PageKey
    grade: int | None
    status: str

    def __post_init__(self) -> None:
        _validate_page_key(self.key)
        if self.status not in JUDGMENT_STATES or (
            self.grade is not None and (type(self.grade) is not int or not 0 <= self.grade <= 3)
        ):
            raise ValueError("Некорректное суждение о странице")
        if self.status == "confirmed" and self.grade is None:
            raise ValueError("У подтверждённого суждения нужна степень")


@dataclass(frozen=True)
class EvidenceGroup:
    """Одна часть ответа. Варианты взаимозаменяемы, ключи внутри варианта совместны."""

    component_id: str
    alternatives: tuple[frozenset[PageKey], ...]
    answerable: bool | None
    required: bool = True

    def __post_init__(self) -> None:
        if not self.component_id or any(not option for option in self.alternatives):
            raise ValueError("Для группы нужны ID и непустые комбинации страниц")
        for option in self.alternatives:
            for key in option:
                _validate_page_key(key)


@dataclass(frozen=True)
class GoldQuestion:
    """Эталон хранится вне поиска; список допустимых MAN может быть шире страниц."""

    q_id: str
    judgments: tuple[PageJudgment, ...] = ()
    groups: tuple[EvidenceGroup, ...] | None = None
    relevant_docs: frozenset[str] | None = None
    answer_type: str = ""
    graded: bool = False
    minimum_relevance: int = 1
    interchangeable_pages: tuple[tuple[PageKey, ...], ...] = ()

    def __post_init__(self) -> None:
        """Проверить, что классы альтернатив имеют одинаковую степень и не пересекаются."""
        grades = {judgment.key: judgment.grade for judgment in self.judgments}
        seen: set[PageKey] = set()
        for options in self.interchangeable_pages:
            for key in options:
                _validate_page_key(key)
            members = set(options)
            if len(members) < 2 or len(members) != len(options) or seen & members:
                raise ValueError("Класс заменяемых страниц должен быть уникальным и непересекающимся")
            values = {grades.get(key) for key in members}
            if len(values) != 1 or None in values:
                raise ValueError("Заменяемые страницы должны иметь одну известную степень релевантности")
            seen.update(members)


@dataclass(frozen=True)
class RankedRun:
    """Выдача по вопросу. None означает, что отдельный этап или замер отсутствует."""

    q_id: str
    hits: tuple[RankedHit, ...]
    manuals: tuple[str, ...] | None = None
    effective_scope: frozenset[str] | None = None
    latency_ms: float | None = None
    oracle: bool = False


def _ndcg(pages: Sequence[PageKey], grades: Mapping[PageKey, int], *, binary: bool, threshold: int) -> float:
    """Посчитать nDCG@10 по зафиксированным суждениям и известному идеалу."""
    def dcg(values: Sequence[int]) -> float:
        """Суммировать экспоненциальный gain с логарифмическим затуханием."""
        return sum((2 ** grade - 1) / log2(i + 2) for i, grade in enumerate(values[:10]))

    values = {key: int(grade >= threshold) if binary else grade for key, grade in grades.items()}
    return dcg([values.get(key, 0) for key in pages]) / dcg(sorted(values.values(), reverse=True))


def _coverage(pages: set[PageKey], groups: tuple[EvidenceGroup, ...] | None) -> bool | None:
    """Проверить все разрешимые обязательные компоненты; неизвестные дают null."""
    required = [g for g in groups or () if g.required and g.answerable is not False]
    if not required or any(g.answerable is None or not g.alternatives for g in required):
        return None
    return all(any(option <= pages for option in group.alternatives) for group in required)


def score(
    run: RankedRun, gold: GoldQuestion, *, allow_proposed: bool = False,
    documents: Mapping[str, dict] | None = None,
) -> dict:
    """Вычислить наблюдаемые метрики одного вопроса с явной доступностью."""
    if run.q_id != gold.q_id:
        raise ValueError("Выдача и эталон имеют разные q_id")
    if run.manuals is not None and len(run.manuals) != len(set(run.manuals)):
        raise ValueError("Дубли MAN в отдельном документном ранге")
    keys = [j.key for j in gold.judgments]
    if len(keys) != len(set(keys)):
        raise ValueError("Конфликтующие или повторные суждения о странице")
    accepted = {"confirmed", "proposed"} if allow_proposed else {"confirmed"}
    grades = {j.key: j.grade for j in gold.judgments if j.status in accepted and j.grade is not None}
    judged = set(grades)
    if gold.minimum_relevance not in (1, 2, 3):
        raise ValueError("Некорректный порог бинарной релевантности")
    pages = unique_pages(run.hits)
    positions = {key: i for i, key in enumerate(pages)}
    # Страницы одного класса закрывают ровно один элемент эталона.
    # Для ранговых метрик учитывается первое извлечённое доказательство.
    for options in gold.interchangeable_pages:
        active_options = [key for key in options if key in grades]
        if not active_options:
            continue
        first = min(active_options, key=lambda key: positions.get(key, len(pages)))
        for key in active_options:
            if key != first:
                del grades[key]
    positive = {key for key, n in grades.items() if n >= gold.minimum_relevance}
    core = evaluate_question(pages, positive)
    known_docs = gold.relevant_docs if gold.relevant_docs is not None else {doc for doc, _ in positive}
    measures = {}
    for k in PAGE_CUTOFFS:
        matched = len(set(pages[:k]) & positive)
        known_recall = getattr(core, f"recall_at_{k}", None)
        measures[f"page_recall_{k}"] = ((known_recall if known_recall is not None else matched / len(positive))
                                         if positive else None)
        measures[f"page_hit_{k}"] = bool(matched) if positive else None
        measures[f"complete_evidence_{k}"] = _coverage(set(pages[:k]), gold.groups)
        if k in (1, 5, 10):
            measures[f"known_precision_{k}"] = matched / k if grades else None
            retrieved = pages[:k]
            measures[f"judged_fraction_{k}"] = (mean(key in judged for key in retrieved)
                                                if judged and retrieved else None)
    ranks = [i for i, key in enumerate(pages[:10], 1) if key in positive]
    measures.update(
        page_rr_10=core.reciprocal_rank_at_10 if core else None,
        page_ap_10=(sum(i / rank for i, rank in enumerate(ranks, 1)) / min(10, len(positive))
                    if positive else None),
        binary_ndcg_10=_ndcg(pages, grades, binary=True, threshold=gold.minimum_relevance) if positive else None,
        graded_ndcg_10=(_ndcg(pages, grades, binary=False, threshold=gold.minimum_relevance)
                        if gold.graded and any(grades.values()) else None),
        full_miss_10=not ranks if positive else None,
        full_known_gold_10=len(ranks) == len(positive) if positive else None,
    )
    document_ranks = [i for i, doc in enumerate(run.manuals or (), 1) if doc in known_docs]
    doc_judged = bool(known_docs) and run.manuals is not None
    for k in DOCUMENT_CUTOFFS:
        found = sum(rank <= k for rank in document_ranks)
        measures[f"doc_hit_{k}"] = bool(found) if doc_judged else None
        measures[f"doc_recall_{k}"] = found / len(known_docs) if doc_judged else None
    first = document_ranks[0] if document_ranks else None
    measures["doc_rr_10"] = (1 / first if first and first <= 10 else 0.0) if doc_judged else None
    measures["first_doc_rank"] = first
    measures["doc_available"] = (bool(known_docs & run.effective_scope)
                                 if known_docs and run.effective_scope is not None else None)
    categories = {documents[d]["category"] for d in known_docs if documents and d in documents}
    brands = {documents[d]["brand"] for d in known_docs if documents and d in documents}
    ranked_categories = [documents[d]["category"] for d, _ in pages[:10] if documents and d in documents]
    measures["wrong_category_10"] = (mean(c not in categories for c in ranked_categories)
                                       if categories and ranked_categories else None)
    top = run.manuals[0] if run.manuals else None
    measures["wrong_brand_top1"] = (documents[top]["brand"] not in brands
                                      if brands and documents and top in documents else None)
    return measures


def evaluate(
    runs: Sequence[RankedRun], gold: Sequence[GoldQuestion], *,
    allow_proposed: bool = False, oracle: bool = False,
    documents: Mapping[str, dict] | None = None, index_stats: Mapping | None = None,
) -> dict:
    """Собрать индивидуальный отчёт, макросредние и разрезы с их знаменателями."""
    reference = {item.q_id: item for item in gold}
    if len(reference) != len(gold) or len({run.q_id for run in runs}) != len(runs):
        raise ValueError("Дубли q_id")
    if {run.q_id for run in runs} != reference.keys():
        raise ValueError("Эталон и выдача должны покрывать один набор q_id")
    if any(run.oracle != oracle for run in runs):
        raise ValueError("Oracle оценивается отдельным прогоном")
    results = {run.q_id: score(run, reference[run.q_id], allow_proposed=allow_proposed,
                              documents=documents) for run in runs}

    def summarize(rows: Sequence[dict]) -> dict:
        """Считать среднее отдельно по вопросам, имеющим нужные суждения."""
        names = dict.fromkeys(key for row in rows for key in row)
        samples = {name: [row[name] for row in rows if row[name] is not None] for name in names}
        return {
            **{name: mean(values) if values else None for name, values in samples.items()},
            "median_doc_rank": median(samples["first_doc_rank"]) if samples.get("first_doc_rank") else None,
            "full_miss_count_10": sum(samples["full_miss_10"]) if samples.get("full_miss_10") else None,
            "full_known_gold_count_10": sum(samples["full_known_gold_10"]) if samples.get("full_known_gold_10") else None,
            "denominators": {name: len(values) for name, values in samples.items()},
        }

    latencies = sorted(run.latency_ms for run in runs if run.latency_ms is not None)
    types = sorted({item.answer_type for item in gold if item.answer_type})
    return {
        "scenario": "proposed" if allow_proposed else "confirmed_only", "oracle": oracle,
        "summary": summarize(list(results.values())),
        "by_answer_type": {name: summarize([results[q] for q in results if reference[q].answer_type == name])
                           for name in types},
        "per_question": results,
        "latency_ms": {"p50": median(latencies) if latencies else None,
                       "p95": latencies[ceil(0.95 * len(latencies)) - 1] if latencies else None,
                       "n": len(latencies)},
        "index_stats": dict(index_stats or {}),
        "null_policy": "нет достаточных подтверждённых суждений, рангов или замеров для этой метрики",
    }
