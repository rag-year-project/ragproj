"""Контрольные примеры методики разбиения, аугментации и агрегации по seed."""

from collections import Counter
from dataclasses import replace
from math import sqrt
from unittest import TestCase

from yearproj.evaluation.rag_study_design import (
    CurveRun,
    assign_family_splits,
    augment_question,
    device_family,
    find_family_overlaps,
    summarize_curve,
)


class AugmentationTest(TestCase):
    def test_paraphrase_changes_only_preapproved_prefix(self) -> None:
        source = "Как правильно отключить Bosch TWK-3A011 от сети 230 В?"
        variant = augment_question(source, seed=15)[0]
        self.assertEqual(variant.kind, "paraphrase")
        self.assertEqual(
            variant.question,
            "Каким образом правильно отключить Bosch TWK-3A011 от сети 230 В?",
        )

    def test_typo_is_one_seeded_swap_in_courtesy(self) -> None:
        protected = ", нужна ли защита 16 А для «Подскажите» на Bosch TWK-3A011?"
        source = "Подскажите" + protected
        first = augment_question(source, seed=8)
        self.assertEqual(first, augment_question(source, seed=8))
        typo = first[1]
        self.assertEqual((typo.kind, typo.seed), ("typo", 8))
        self.assertTrue(typo.question.endswith(protected))
        self.assertNotEqual(typo.question, source)
        i = int(typo.transformation.split(":")[1])
        self.assertEqual(source[i : i + 2], typo.question[i : i + 2][::-1])

    def test_no_safe_word_in_question_body(self) -> None:
        source = "Что означает дисплей «Пожалуйста, подскажите» модели РЭ-1?"
        (variant,) = augment_question(source, seed=8)
        self.assertEqual(variant.question, "Пожалуйста, подскажите: " + source)
        self.assertEqual(augment_question("Сообщение без вопроса", seed=8), ())

    def test_interrogative_typo_preserves_model_and_measurement(self) -> None:
        source = "Сколько минут применяется диапазон 30–50 °C у De’Longhi ECAM350.55?"
        typo = augment_question(source, seed=8)[1]
        self.assertEqual(
            typo.question.split(maxsplit=1)[1], source.split(maxsplit=1)[1]
        )


class GroupSplitTest(TestCase):
    def test_family_normalization_reuses_retrieval(self) -> None:
        self.assertEqual(
            device_family("De’Longhi", "Кофеварка"),
            device_family("de-longhi", "кофемашина"),
        )

    def test_reproducibility_and_family_integrity(self) -> None:
        families = {
            f"q-{i}-{j}": (f"brand{i}", "group") for i in range(10) for j in range(2)
        }
        result = assign_family_splits(families, seed=8)
        self.assertEqual(
            result, assign_family_splits(dict(reversed(list(families.items()))), seed=8)
        )
        self.assertEqual(
            Counter(result.values()),
            {
                "train": 14,
                "validation": 4,
                "test": 2,
            },
        )
        self.assertEqual(find_family_overlaps(families, result), ())

    def test_small_set_retains_all_three_splits(self) -> None:
        families = {f"id{i}": (f"brand{i}", "group") for i in range(3)}
        self.assertEqual(
            set(assign_family_splits(families, seed=3).values()),
            {"train", "validation", "test"},
        )
        with self.assertRaises(ValueError):
            assign_family_splits({"id0": ("same", "group")}, seed=3)

    def test_audit_reports_cross_part_questions(self) -> None:
        family = device_family("Bosch", "посуда")
        overlaps = find_family_overlaps(
            dict.fromkeys(("q1", "q2", "q3"), family),
            {"q1": "development", "q2": "validation", "q3": "development"},
        )
        self.assertEqual(overlaps[0].family, family)
        self.assertEqual(
            overlaps[0].questions_by_split,
            {"development": ("q1", "q3"), "validation": ("q2",)},
        )
        with self.assertRaises(ValueError):
            find_family_overlaps({"q1": family}, {})


class CurveTest(TestCase):
    base = CurveRun(
        "method-a",
        "pilot-v1-validation",
        "recall@5",
        "training_examples",
        20,
        2,
        0.25,
        10,
    )

    def test_average_sample_sd_and_missing_seed(self) -> None:
        (point,) = summarize_curve(
            [
                self.base,
                replace(self.base, seed=1, value=None, denominator=0),
                replace(self.base, seed=4, value=0.75, denominator=15),
            ]
        )
        self.assertEqual(point.mean, 0.5)
        self.assertAlmostEqual(point.sample_std, sqrt(0.125))
        self.assertEqual(point.measured_seeds, (2, 4))
        self.assertEqual(point.missing_seeds, (1,))
        self.assertEqual(point.denominators, {1: 0, 2: 10, 4: 15})

    def test_dimensions_remain_separate_and_single_seed_has_no_std(self) -> None:
        points = summarize_curve(
            [
                self.base,
                replace(self.base, evaluation_set="gold-v2"),
                replace(self.base, size_axis="evaluation_examples"),
            ]
        )
        self.assertEqual(len(points), 3)
        self.assertTrue(all(p.sample_std is None for p in points))
        (point,) = summarize_curve([replace(self.base, value=None, denominator=0)])
        self.assertEqual(
            (point.mean, point.sample_std, point.missing_seeds), (None, None, (2,))
        )

    def test_invalid_or_duplicate_measurements(self) -> None:
        with self.assertRaises(ValueError):
            summarize_curve([self.base, self.base])
        for updates in (
            {"seed": True},
            {"value": float("nan")},
            {"value": 1.0, "denominator": 0},
        ):
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                replace(self.base, **updates)
