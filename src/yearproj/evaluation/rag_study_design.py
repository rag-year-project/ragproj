"""Контролируемые аугментации, разбиения и сводки измерений для RAG."""

import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from random import Random
from statistics import mean, stdev
from typing import Literal

from yearproj.retrieval.retrieval_context import model_key
from yearproj.retrieval.staged_retrieval import category_key

DeviceFamily = tuple[str, str]
Split = Literal["train", "validation", "test"]
CurveAxis = Literal["training_examples", "evaluation_examples"]

_SPLITS: tuple[Split, ...] = ("train", "validation", "test")
_PARAPHRASE_PREFIXES = (
    ("подскажите, пожалуйста, ", "пожалуйста, подскажите, "),
    ("расскажите, пожалуйста, ", "пожалуйста, расскажите, "),
    ("где можно найти ", "где найти "),
    ("как правильно ", "каким образом правильно "),
    ("что делать, если ", "как поступить, если "),
)
_TYPO_PREFIX = re.compile(
    r"^[\s]*(?:подскажите|пожалуйста|расскажите|поясните|скажите|помогите|"
    r"здравствуйте|привет|объясните|какой|какая|какое|какие|каких|какого|"
    r"какую|каким|когда|почему|сколько|зачем|где|как)(?![\w-])",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class QuestionVariant:
    """Преобразование привязано к исходной строке и её семейству через родительский ID."""

    kind: Literal["paraphrase", "typo"]
    question: str
    transformation: str
    seed: int | None = None


def augment_question(question: str, *, seed: int) -> tuple[QuestionVariant, ...]:
    """Изменить только вводную конструкцию или одно начальное слово из списка.

    Условия, цифры, единицы, модель и цитируемые надписи остаются неизменными.
    Для вопроса без безопасного начального слова вариант с опечаткой отсутствует.
    """
    if type(seed) is not int:
        raise ValueError("seed должен быть целым числом")
    original = question.strip()
    if not original or "?" not in original:
        return ()

    lowered = original.casefold()
    for prefix, replacement in _PARAPHRASE_PREFIXES:
        if lowered.startswith(prefix):
            title = (
                replacement[0].upper() + replacement[1:]
                if original[0].isupper()
                else replacement
            )
            variants = [
                QuestionVariant(
                    "paraphrase",
                    title + original[len(prefix) :],
                    f"prefix:{prefix.strip()}",
                )
            ]
            break
    else:
        variants = [
            QuestionVariant(
                "paraphrase", "Пожалуйста, подскажите: " + original, "courtesy_prefix"
            )
        ]

    match = _TYPO_PREFIX.match(original)
    if match:
        word = match.group()
        positions = [
            i
            for i in range(len(word) - 1)
            if word[i].casefold() != word[i + 1].casefold()
            and word[i].isupper() == word[i + 1].isupper()
        ]
        if not positions:
            return tuple(variants)
        i = Random(seed).choice(positions)
        typo = word[:i] + word[i + 1] + word[i] + word[i + 2 :]
        variants.append(
            QuestionVariant(
                "typo",
                typo + original[match.end() :],
                f"adjacent_swap:{match.start() + i}",
                seed,
            )
        )
    return tuple(variants)


def device_family(brand: str, category: str) -> DeviceFamily:
    """Выделить укрупнённую группу бренда и категории по паспорту корпуса."""
    family = (model_key(brand), category_key(category))
    if not all(family):
        raise ValueError("Для семейства необходимы непустые бренд и категория")
    return family


@dataclass(frozen=True)
class FamilyOverlap:
    """Семейство и идентификаторы вопросов, оказавшиеся в разных частях."""

    family: DeviceFamily
    questions_by_split: dict[str, tuple[str, ...]]


def find_family_overlaps(
    family_by_question: Mapping[str, DeviceFamily], split_by_question: Mapping[str, str]
) -> tuple[FamilyOverlap, ...]:
    """Проверить готовое разбиение, включая нестандартные имена открытых частей."""
    if family_by_question.keys() != split_by_question.keys():
        raise ValueError("Семейства и части должны охватывать одни и те же вопросы")
    grouped: dict[DeviceFamily, dict[str, list[str]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for question, family in family_by_question.items():
        if not all(family) or not split_by_question[question].strip():
            raise ValueError("Вопрос должен иметь семейство и часть")
        grouped[family][split_by_question[question]].append(question)
    return tuple(
        FamilyOverlap(
            family, {part: tuple(sorted(ids)) for part, ids in sorted(parts.items())}
        )
        for family, parts in sorted(grouped.items())
        if len(parts) > 1
    )


def assign_family_splits(
    family_by_question: Mapping[str, DeviceFamily],
    *,
    seed: int,
    weights: Sequence[int] = (7, 2, 1),
) -> dict[str, Split]:
    """Разделить целые семейства в порядке train/validation/test.

    Квоты относятся к числу семейств и округляются методом наибольших остатков.
    При малом числе семейств каждой части выделяется хотя бы одно семейство.
    """
    if (
        type(seed) is not int
        or len(weights) != len(_SPLITS)
        or any(type(weight) is not int or weight < 1 for weight in weights)
    ):
        raise ValueError("Нужны целочисленный seed и три положительных веса")
    families = sorted(set(family_by_question.values()))
    if len(families) < len(_SPLITS) or any(not all(family) for family in families):
        raise ValueError("Для разбиения нужны как минимум три непустых семейства")
    Random(seed).shuffle(families)

    total_weight = sum(weights)
    target = [len(families) * weight for weight in weights]
    quotients = [divmod(value, total_weight) for value in target]
    counts = [quotient for quotient, _ in quotients]
    by_remainder = sorted(range(len(counts)), key=lambda i: (-quotients[i][1], i))
    for i in by_remainder[: len(families) - sum(counts)]:
        counts[i] += 1
    for i in range(len(counts)):
        if not counts[i]:
            donor = max(
                (j for j, count in enumerate(counts) if count > 1),
                key=lambda j: counts[j] * total_weight - target[j],
            )
            counts[donor] -= 1
            counts[i] = 1

    split_by_family = {}
    start = 0
    for part, count in zip(_SPLITS, counts, strict=True):
        split_by_family.update(dict.fromkeys(families[start : start + count], part))
        start += count
    return {qid: split_by_family[family] for qid, family in family_by_question.items()}


@dataclass(frozen=True)
class CurveRun:
    """Сохранённое измерение одной конфигурации и seed при одном размере."""

    configuration: str
    evaluation_set: str
    metric: str
    size_axis: CurveAxis
    subset_size: int
    seed: int
    value: float | None
    denominator: int

    def __post_init__(self) -> None:
        if (
            not all(
                isinstance(label, str) and label.strip()
                for label in (self.configuration, self.evaluation_set, self.metric)
            )
            or self.size_axis not in ("training_examples", "evaluation_examples")
            or type(self.subset_size) is not int
            or self.subset_size < 1
            or type(self.seed) is not int
            or type(self.denominator) is not int
            or self.denominator < 0
            or (
                self.value is not None
                and (
                    type(self.value) not in (int, float)
                    or not isfinite(self.value)
                    or not self.denominator
                )
            )
        ):
            raise ValueError("Некорректные поля фактического измерения")

    @property
    def group(self) -> tuple[str, str, str, CurveAxis, int]:
        """Группировать только сравнимые измерения."""
        return (
            self.configuration,
            self.evaluation_set,
            self.metric,
            self.size_axis,
            self.subset_size,
        )


@dataclass(frozen=True)
class CurvePoint:
    """Среднее и выборочное стандартное отклонение между seed."""

    configuration: str
    evaluation_set: str
    metric: str
    size_axis: CurveAxis
    subset_size: int
    mean: float | None
    sample_std: float | None
    measured_seeds: tuple[int, ...]
    missing_seeds: tuple[int, ...]
    denominators: dict[int, int]


def summarize_curve(runs: Iterable[CurveRun]) -> tuple[CurvePoint, ...]:
    """Оставить null без подстановок и не объединять разные наборы оценки."""
    groups: dict[tuple[str, str, str, CurveAxis, int], dict[int, CurveRun]] = (
        defaultdict(dict)
    )
    for run in runs:
        by_seed = groups[run.group]
        if run.seed in by_seed:
            raise ValueError(f"Повторное измерение для {run.group} и seed={run.seed}")
        by_seed[run.seed] = run

    points = []
    for group, by_seed in sorted(groups.items()):
        seeds = sorted(by_seed)
        known = {
            seed: by_seed[seed].value
            for seed in seeds
            if by_seed[seed].value is not None
        }
        points.append(
            CurvePoint(
                *group,
                mean(known.values()) if known else None,
                stdev(known.values()) if len(known) > 1 else None,
                tuple(known),
                tuple(seed for seed in seeds if seed not in known),
                {seed: by_seed[seed].denominator for seed in seeds},
            )
        )
    return tuple(points)
