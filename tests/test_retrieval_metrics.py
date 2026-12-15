"""Контрольные расчёты Recall и MRR без обращения к корпусу.

В тестах используются только синтетические пары документа и страницы.
Ожидания получены вручную из числа совпадений и их рангов.
"""

import unittest

from yearproj.evaluation.retrieval_metrics import (
    PageKey,
    QuestionMetrics,
    RetrievalSummary,
    aggregate_metrics,
    evaluate_question,
)


class RetrievalMetricsTest(unittest.TestCase):
    """Проверки метрик одного вопроса и итогового макросреднего."""

    def test_single_gold_reference_ranks(self) -> None:
        """Ранги 1, 3, 5, 8 и промах дают средние из плана проекта.

        Доли равны 1/5, 3/5 и 4/5. Сумма обратных рангов включает
        четыре совпадения и ноль за промах.
        """
        gold = ("MAN-1", 1)
        distractors = [("MAN-2", n) for n in range(1, 11)]
        rankings = [
            distractors[:rank - 1] + [gold] + distractors[rank:]
            for rank in (1, 3, 5, 8)
        ] + [distractors]
        summary = aggregate_metrics(
            evaluate_question(ranking, [gold]) for ranking in rankings
        )
        self.assertEqual(summary.evaluated_questions, 5)
        self.assertEqual(summary.unjudged_questions, 0)
        self.assertEqual(
            (summary.recall_at_1, summary.recall_at_5, summary.recall_at_10),
            (0.2, 0.6, 0.8),
        )
        self.assertIsNotNone(summary.mrr_at_10)
        self.assertAlmostEqual(summary.mrr_at_10, 199 / 600, places=12)

    def test_multi_gold_counts_all_relevant_pages(self) -> None:
        """Три релевантных страницы на рангах 1, 5, 7 дают 1/3, 2/3, 1.

        Повтор эталонного ключа не увеличивает знаменатель. RR
        зависит только от первого совпадения и равен 1.
        """
        a, b, c = ("MAN-1", 1), ("MAN-1", 2), ("MAN-2", 1)
        ranking = [
            a, ("MAN-3", 1), ("MAN-3", 2), ("MAN-3", 3),
            b, ("MAN-3", 4), c,
        ]
        self.assertEqual(
            evaluate_question(iter(ranking), iter([a, b, c, b])),
            QuestionMetrics(1 / 3, 2 / 3, 1.0, 1.0),
        )

    def test_short_ranking_preserves_gold_denominator(self) -> None:
        """Из двух эталонных страниц вернулась одна на ранге 2.

        Recall@1 равен нулю, Recall@5 и Recall@10 равны 1/2,
        RR@10 равен 1/2. Короткая выдача не завышает Recall.
        """
        a, b = ("MAN-1", 2), ("MAN-2", 2)
        self.assertEqual(
            evaluate_question([("MAN-3", 2), a], [a, b]),
            QuestionMetrics(0.0, 0.5, 0.5, 0.5),
        )

    def test_cutoff_includes_rank_10_and_excludes_rank_11(self) -> None:
        """Один эталон попадает точно на ранг 10 или ровно за границу.

        В первом случае Recall@10 равен 1, а RR равен 0.1. Во втором
        обе метрики равны нулю. Это проверяет индексацию с единицы.
        """
        gold = ("MAN-1", 1)
        distractors = [("MAN-2", n) for n in range(1, 11)]
        self.assertEqual(
            evaluate_question([*distractors[:9], gold], [gold]),
            QuestionMetrics(0.0, 0.0, 1.0, 0.1),
        )
        self.assertEqual(
            evaluate_question([*distractors, gold], [gold]),
            QuestionMetrics(0.0, 0.0, 0.0, 0.0),
        )

    def test_page_keys_match_by_full_document_id_and_page(self) -> None:
        """Совпадения только номера страницы или части ID недостаточно.

        При эталоне MAN-1:1 выдача MAN-10:1 и MAN-1:2 даёт два
        промаха. Это исключает сопоставление по подстроке или одному ID.
        """
        self.assertEqual(
            evaluate_question([("MAN-10", 1), ("MAN-1", 2)], [("MAN-1", 1)]),
            QuestionMetrics(0.0, 0.0, 0.0, 0.0),
        )

    def test_empty_results_for_judged_question_are_zero(self) -> None:
        """Вопрос с эталоном и пустой выдачей даёт четыре нуля.

        Агрегация учитывает его как оценённый вопрос, иначе среднее
        было бы смещено в пользу успешных запросов.
        """
        row = evaluate_question([], [("MAN-1", 1)])
        self.assertEqual(row, QuestionMetrics(0.0, 0.0, 0.0, 0.0))
        self.assertEqual(
            aggregate_metrics([row]), RetrievalSummary(1, 0, 0, 0, 0, 0)
        )

    def test_empty_or_missing_gold_is_counted_separately(self) -> None:
        """None и пустой эталон пропускаются, а промах учитывается.

        Один успех и один промах дают среднее 1/2 по четырём метрикам,
        хотя всего передано четыре вопроса.
        """
        gold = ("MAN-1", 1)
        unused_ranking = iter([gold])
        rows = [
            evaluate_question(unused_ranking, None),
            evaluate_question([gold], []),
            evaluate_question([gold], [gold]),
            evaluate_question([], [gold]),
        ]
        self.assertEqual(rows[:2], [None, None])
        self.assertEqual(next(unused_ranking), gold)
        self.assertEqual(
            aggregate_metrics(iter(rows)),
            RetrievalSummary(2, 2, 0.5, 0.5, 0.5, 0.5),
        )

    def test_no_judged_questions_leave_macro_scores_undefined(self) -> None:
        """Пустой набор и набор без эталонов дают неопределённые средние.

        Счётчик пропусков различает входы. Это защищает от деления
        на ноль и от выдачи фиктивных нулевых метрик.
        """
        self.assertEqual(
            aggregate_metrics([]),
            RetrievalSummary(0, 0, None, None, None, None),
        )
        self.assertEqual(
            aggregate_metrics([None, None]),
            RetrievalSummary(0, 2, None, None, None, None),
        )

    def test_macro_weights_questions_equally(self) -> None:
        """Вопросы с разным числом эталонных страниц имеют равный вес.

        Полный успех по одной странице и Recall 1/4 по второму
        вопросу дают (1 + 1/4)/2 = 5/8, а не отношение 2/5.
        """
        only = ("MAN-1", 1)
        many = [("MAN-2", n) for n in range(1, 5)]
        summary = aggregate_metrics([
            evaluate_question([only], [only]),
            evaluate_question(many[:1], many),
        ])
        self.assertEqual(
            summary, RetrievalSummary(2, 0, 5 / 8, 5 / 8, 5 / 8, 1)
        )

    def test_duplicates_raise_inside_and_outside_cutoff(self) -> None:
        """Дубль на ранге 2 или 11 делает выдачу некорректной.

        Ошибка должна содержать исходный ранг. Так нельзя случайно
        улучшить RR, сдвинув страницы при удалении дублей.
        """
        a = ("MAN-1", 1)
        distractors = [("MAN-2", n) for n in range(1, 10)]
        for ranking, duplicate_rank in (
            ([a, a], 2), ([a, *distractors, a], 11)
        ):
            with self.subTest(duplicate_rank=duplicate_rank):
                with self.assertRaisesRegex(
                    ValueError,
                    rf"Повторный результат на ранге {duplicate_rank}",
                ):
                    evaluate_question(ranking, [a])

    def test_invalid_physical_page_or_id_is_rejected(self) -> None:
        """Логическое значение, отрицательный номер и пустой ID отклонены.

        Проверяются и эталон, и выдача. Это блокирует совпадение
        True с единицей и обработку некорректных координат.
        """
        good = ("MAN-1", 1)
        invalid: list[PageKey] = [("MAN-1", True), ("MAN-1", -1), ("", 1)]
        for key in invalid:
            with self.subTest(key=key):
                with self.assertRaisesRegex(ValueError, "ключ страницы"):
                    evaluate_question([key], [good])
                with self.assertRaisesRegex(ValueError, "ключ страницы"):
                    evaluate_question([good], [key])


if __name__ == "__main__":
    unittest.main()
