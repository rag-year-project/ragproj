"""Агрегация экспертных суждений для будущего генератора ответов."""

from dataclasses import dataclass
from statistics import mean
from typing import Literal

Rating = Literal[0, 1, 2]


@dataclass(frozen=True)
class ClaimReview:
    """Экспертное суждение об одном проверяемом утверждении и его ссылках."""

    correctness: Rating | None
    faithfulness: Rating | None
    cited: bool
    citation_correctness: tuple[Rating | None, ...] = ()


@dataclass(frozen=True)
class AnswerReview:
    """Раздельные суждения о фактах, компонентах, уточнении и отказе."""

    claims: tuple[ClaimReview, ...]
    component_ratings: tuple[Rating | None, ...] | None = None
    clarification_quality: Rating | None = None
    abstention_quality: Rating | None = None


def score_answer(review: AnswerReview) -> dict[str, float | None]:
    """Вернуть макросредние 0–1, оставив отсутствующие суждения неизвестными."""

    def scaled(values: tuple[Rating | None, ...]) -> float | None:
        """Усреднить экспертные оценки по оценённым единицам."""
        known = [rating for rating in values if rating is not None]
        if any(type(rating) is not int or rating not in (0, 1, 2) for rating in known):
            raise ValueError("Экспертная оценка должна быть целой от 0 до 2")
        return mean(known) / 2 if known else None

    return {
        "answer_correctness": scaled(tuple(c.correctness for c in review.claims)),
        "faithfulness": scaled(tuple(c.faithfulness for c in review.claims)),
        "answer_completeness": scaled(review.component_ratings or ()),
        "citation_correctness": scaled(
            tuple(r for c in review.claims for r in c.citation_correctness)
        ),
        "citation_coverage": mean(c.cited for c in review.claims)
        if review.claims
        else None,
        "clarification_quality": scaled((review.clarification_quality,)),
        "abstention_quality": scaled((review.abstention_quality,)),
    }


def grounded_answer_success(
    review: AnswerReview | None,
    *,
    expected_status: str | None,
    observed_status: str | None,
    applicability: Rating | None = None,
    technical_failure: bool = False,
) -> int | None:
    """Предлагаемая строгая GASR по проверенным условиям для одного запуска."""
    if technical_failure:
        return 0
    if expected_status is None:
        return None
    if expected_status not in {
        "answered",
        "partial",
        "needs_clarification",
        "insufficient_evidence",
    }:
        raise ValueError("Для GASR нужен статус из рабочего контракта ответа")
    if observed_status != expected_status:
        return 0
    if review is None:
        return None

    if expected_status == "needs_clarification":
        conditions = [review.clarification_quality]
    elif expected_status == "insufficient_evidence":
        conditions = [review.abstention_quality]
    else:
        if not review.claims:
            return 0
        conditions = [applicability, *(review.component_ratings or (None,))]
        for claim in review.claims:
            conditions.extend((claim.correctness, claim.faithfulness))
            conditions.extend(
                (claim.citation_correctness or (None,)) if claim.cited else (0,)
            )

    if any(
        value is not None and (type(value) is not int or value not in (0, 1, 2))
        for value in conditions
    ):
        raise ValueError("Для GASR применимые суждения задаются целым числом от 0 до 2")
    if any(value in (0, 1) for value in conditions):
        return 0
    return None if None in conditions else 1
