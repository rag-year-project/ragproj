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
        "citation_correctness": scaled(tuple(r for c in review.claims for r in c.citation_correctness)),
        "citation_coverage": mean(c.cited for c in review.claims) if review.claims else None,
        "clarification_quality": scaled((review.clarification_quality,)),
        "abstention_quality": scaled((review.abstention_quality,)),
    }
