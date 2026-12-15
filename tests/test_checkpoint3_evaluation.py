"""Метрики выдачи и рубрика будущего генератора."""

import unittest
from dataclasses import replace
from math import log2
from pathlib import Path
from runpy import run_path

from yearproj.evaluation.answer_evaluation import (
    AnswerReview,
    ClaimReview,
    score_answer,
)
from yearproj.evaluation.evaluation_pipeline import (
    EvidenceGroup,
    GoldQuestion,
    PageJudgment,
    RankedRun,
    evaluate,
    score,
)
from yearproj.retrieval.retrieval_contract import RankedHit


class OfficialCoverageTests(unittest.TestCase):
    """Пройти тот же загрузчик разметки, который использует официальный CLI."""

    @staticmethod
    def component(name: str, pages: list[list[int]], *, answerable: bool | None = True,
                  status: str = "confirmed", required: bool = True) -> dict:
        """Представить одну группу в JSON-формате пилота."""
        return {"component_id": name, "status": status, "answerable": answerable, "required": required,
                "alternatives": [[["MAN-1", n] for n in group] for group in pages]}

    def reference(self, q_id: str, *groups: dict, draft: bool = False) -> GoldQuestion:
        """Загрузить эталон через CLI без запуска поисковой системы."""
        runner = Path(__file__).resolve().parents[1] / "scripts/evaluate_checkpoint3.py"
        loader = run_path(str(runner))["_gold"]
        dataset = {"questions": [{"q_id": q_id, "judgments": []}]}
        return loader(dataset, {"answers": [{"q_id": q_id, "components": groups}]}, draft=draft)[0]

    @staticmethod
    def run_pages(q_id: str, *pages: int) -> RankedRun:
        """Создать ранжированный список физически различных страниц."""
        return RankedRun(q_id, tuple(RankedHit("MAN-1", n, 1.0) for n in pages))

    def test_all_confirmed_groups_found(self) -> None:
        """CER@3 равен 1, если найдены страницы обеих утверждённых групп."""
        gold = self.reference("q", self.component("a", [[1]]), self.component("b", [[2]]))
        self.assertIs(score(self.run_pages("q", 1, 2), gold)["complete_evidence_3"], True)

    def test_confirmed_missing_group_is_miss(self) -> None:
        """CER@3 равен 0, если отсутствует одна известная обязательная группа."""
        gold = self.reference("q", self.component("a", [[1]]), self.component("b", [[2]]))
        self.assertIs(score(self.run_pages("q", 1), gold)["complete_evidence_3"], False)

    def test_pending_required_group_excludes_question_from_macro(self) -> None:
        """Частичное утверждение даёт null независимо от выдачи и не меняет знаменатель."""
        good, pending = self.component("a", [[1]]), self.component("b", [[2]], status="proposed")
        gold = self.reference("q", good, pending)
        scored = self.reference("r", good)
        for pages in ((1,), (1, 2)):
            with self.subTest(pages=pages):
                result = evaluate((self.run_pages("q", *pages), self.run_pages("r", 1)), (gold, scored))
                self.assertIsNone(result["per_question"]["q"]["complete_evidence_3"])
                self.assertEqual(result["summary"]["denominators"]["complete_evidence_3"], 1)
                self.assertEqual(result["summary"]["complete_evidence_3"], 1)
        proposed = self.reference("q", good, pending, draft=True)
        self.assertIs(score(self.run_pages("q", 1), proposed)["complete_evidence_3"], False)

    def test_confirmed_unknown_answerability_is_null(self) -> None:
        """Утверждённая отметка о неизвестной разрешимости не превращается в пропуск."""
        gold = self.reference("q", self.component("a", [[1]]), self.component("b", [], answerable=None))
        self.assertIsNone(score(self.run_pages("q", 1), gold)["complete_evidence_3"])

    def test_confirmed_unanswerable_part_is_excluded(self) -> None:
        """Доказанная неразрешимость части допускает оценку остальных частей."""
        known = self.component("a", [[1]])
        unknown = self.component("b", [], answerable=False)
        gold = self.reference("q", known, unknown)
        self.assertIs(score(self.run_pages("q", 1), gold)["complete_evidence_3"], True)
        pending = self.reference("q", known, {**unknown, "status": "proposed"})
        self.assertIsNone(score(self.run_pages("q", 1), pending)["complete_evidence_3"])

    def test_entirely_unanswerable_question_is_null(self) -> None:
        """При нуле разрешимых групп CER не определяется."""
        gold = self.reference("q", self.component("a", [], answerable=False))
        self.assertIsNone(score(self.run_pages("q", 1), gold)["complete_evidence_3"])

    def test_joint_and_alternative_sets_with_duplicate_chunks(self) -> None:
        """Пара p1+p2 и p3 взаимозаменяемы, повтор чанка p1 не занимает top-K."""
        gold = self.reference("q", self.component("a", [[1, 2], [3]]),
                              self.component("optional", [], status="proposed", required=False))
        hits = (
            RankedHit("MAN-1", 1, 1.0, chunk_id="a", start=0, end=1),
            RankedHit("MAN-1", 1, 0.9, chunk_id="b", start=1, end=2),
            RankedHit("MAN-1", 1, 0.85, chunk_id="c", start=2, end=3),
            RankedHit("MAN-1", 2, 0.8),
        )
        result = score(RankedRun("q", hits), gold)
        self.assertIs(result["complete_evidence_1"], False)
        self.assertIs(result["complete_evidence_3"], True)
        self.assertIs(score(self.run_pages("q", 3), gold)["complete_evidence_1"], True)


class EvaluationTests(unittest.TestCase):
    """Заранее вычисленные примеры макрооценки и неполной разметки."""

    def test_equal_grade_alternatives_count_once(self) -> None:
        """Две подтверждённые страницы класса дают один зачёт при частичном утверждении."""
        a, b, c = (("MAN-1", i) for i in (1, 2, 3))
        gold = GoldQuestion("q", (
            PageJudgment(a, 2, "confirmed"), PageJudgment(b, 2, "confirmed"),
            PageJudgment(c, 2, "proposed"),
        ), graded=True, minimum_relevance=2, interchangeable_pages=((a, b, c),))
        run = RankedRun("q", (RankedHit(*b, 1.0), RankedHit(*a, 0.9)))
        result = score(run, gold)
        self.assertEqual(result["page_recall_1"], 1)
        self.assertEqual(result["known_precision_5"], 0.2)
        self.assertEqual(result["graded_ndcg_10"], 1)

    def test_invalid_ranked_alternative_classes_rejected(self) -> None:
        """Разные оценки, пересечения и отсутствие известной оценки отвергаются."""
        a, b, c, d = (("MAN-1", i) for i in (1, 2, 3, 4))
        labels = tuple(PageJudgment(key, n, "confirmed") for key, n in ((a, 2), (b, 2), (c, 2), (d, 3)))
        for options in (((a, d),), ((a, b), (b, c)), ((a, ("MAN-1", 5)),)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                GoldQuestion("q", labels, interchangeable_pages=options)

    def test_auxiliary_grade_only_affects_graded_ranking(self) -> None:
        """Оценка 1 имеет gain для graded nDCG и не создаёт бинарный эталон."""
        gold = GoldQuestion("q", (PageJudgment(("MAN-1", 1), 1, "proposed"),),
                            graded=True, minimum_relevance=2)
        result = score(RankedRun("q", (RankedHit("MAN-1", 1, 1.0),)), gold, allow_proposed=True)
        self.assertIsNone(result["page_recall_10"])
        self.assertEqual(result["graded_ndcg_10"], 1)

    def test_grades_and_chunk_deduplication(self):
        ranked = RankedRun("q", (
            RankedHit("MAN-1", 1, 0.95, chunk_id="a", start=0, end=1),
            RankedHit("MAN-1", 1, 0.9, chunk_id="b", start=1, end=2),
            RankedHit("MAN-2", 1, 0.4),
            RankedHit("MAN-2", 2, 0.3),
        ), ("MAN-3", "MAN-2", "MAN-1"), frozenset({"MAN-3", "MAN-2"}))
        reference = GoldQuestion("q", (
            PageJudgment(("MAN-2", 1), 3, "confirmed"),
            PageJudgment(("MAN-2", 2), 2, "proposed"),
            PageJudgment(("MAN-1", 1), None, "unknown"),
        ), relevant_docs=frozenset({"MAN-1", "MAN-2"}), graded=True, minimum_relevance=2)
        strict = score(ranked, reference)
        self.assertEqual(strict["page_rr_10"], 1 / 2)
        self.assertEqual(strict["page_recall_3"], 1)
        self.assertEqual(strict["known_precision_5"], 1 / 5)
        self.assertEqual(strict["page_ap_10"], 1 / 2)
        self.assertEqual(strict["doc_recall_3"], 1)
        self.assertEqual(strict["doc_rr_10"], 1 / 2)
        self.assertTrue(strict["doc_available"])
        draft = score(ranked, reference, allow_proposed=True)
        self.assertAlmostEqual(draft["graded_ndcg_10"], (7 / log2(3) + 3 / log2(4)) / (7 + 3 / log2(3)))
        self.assertAlmostEqual(draft["binary_ndcg_10"], (1 / log2(3) + 1 / log2(4)) / (1 + 1 / log2(3)))
        self.assertAlmostEqual(draft["page_ap_10"], (1 / 2 + 2 / 3) / 2)

    def test_complete_alternatives_unknown_and_empty(self):
        hits = tuple(RankedHit("MAN-1", n, 1.0) for n in (1, 3, 4))
        cases = (
            EvidenceGroup("manual", (frozenset({("MAN-1", 1), ("MAN-1", 3)}),
                                     frozenset({("MAN-2", 4)})), True),
            EvidenceGroup("rule", (frozenset({("MAN-1", 4)}),), True),
            EvidenceGroup("undocumented", (), False),
        )
        gold = GoldQuestion("q", groups=cases)
        evaluated = score(RankedRun("q", hits), gold)
        self.assertFalse(evaluated["complete_evidence_1"])
        self.assertTrue(evaluated["complete_evidence_3"])
        self.assertIsNone(evaluated["page_recall_10"])
        undecided = replace(gold, groups=(*cases, EvidenceGroup("unknown", (), None)))
        self.assertIsNone(score(RankedRun("q", hits), undecided)["complete_evidence_10"])
        judged = GoldQuestion("q", (PageJudgment(("MAN-1", 5), 3, "confirmed"),))
        self.assertEqual(score(RankedRun("q", ()), judged)["page_recall_100"], 0)

    def test_macro_denominators_latency_and_oracle(self):
        a = RankedRun("a", (RankedHit("MAN-1", 1, 2.0),), latency_ms=5)
        b = RankedRun("b", (), latency_ms=15)
        gold = (GoldQuestion("a", (PageJudgment(("MAN-1", 1), 3, "confirmed"),), answer_type="Text"),
                GoldQuestion("b", answer_type="Image"))
        result = evaluate((a, b), gold, index_stats={"bytes": 25})
        self.assertEqual(result["summary"]["denominators"]["page_recall_10"], 1)
        self.assertEqual(result["latency_ms"], {"p50": 10.0, "p95": 15, "n": 2})
        self.assertIsNone(result["by_answer_type"]["Image"]["page_recall_10"])
        self.assertEqual(result["index_stats"], {"bytes": 25})
        with self.assertRaises(ValueError):
            evaluate((replace(a, oracle=True), b), gold)
        self.assertTrue(evaluate((replace(a, oracle=True),), gold[:1], oracle=True)["oracle"])

    def test_generation_rubric_separates_correctness_and_support(self):
        review = AnswerReview((ClaimReview(2, 0, True, (0,)), ClaimReview(1, None, False)),
                              (2, 0), clarification_quality=2)
        result = score_answer(review)
        self.assertEqual(result["answer_correctness"], 0.75)
        self.assertEqual(result["faithfulness"], 0)
        self.assertEqual(result["answer_completeness"], 0.5)
        self.assertEqual(result["citation_coverage"], 0.5)
        self.assertIsNone(result["abstention_quality"])
