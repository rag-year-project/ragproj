"""Ручная проверка оценочного протокола нескольких допустимых мануалов."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from test_staged_retrieval import release

from yearproj.retrieval.staged_retrieval import Query

# CLI-скрипты находятся в checkout. Изолированный Python исключает cwd из sys.path.
with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
    from scripts.evaluate_lexical_v3 import Case, _metrics


class StagedEvaluationTests(unittest.TestCase):
    """Разделить попадание, полноту и вопросы, ожидающие уточнения."""

    def test_multiple_manuals_and_precision_with_short_rank(self) -> None:
        """Одно попадание из двух даёт Hit@1=1, Recall@1=1/2 и AP@10=1/2."""
        corpus = release()
        case = Case("delonghi", "example", Query("помпа"),
                    frozenset({("MAN-1", 1), ("MAN-2", 1)}), "multiple_documents")
        one = frozenset({"MAN-2"})
        metrics = _metrics([("MAN-2", 1)], ["MAN-2"], case, one, one, corpus)
        self.assertEqual(metrics["doc_recall_1"], 0.5)
        self.assertTrue(metrics["doc_hit_1"])
        self.assertEqual(metrics["page_recall_10"], 0.5)
        self.assertEqual(metrics["known_precision_10"], 0.1)
        self.assertEqual(metrics["page_ap_10"], 0.5)
        self.assertEqual(metrics["stage1_excluded_gold_doc_fraction"], 0.5)

    def test_clarification_has_no_ordinary_metrics(self) -> None:
        """Поиск запускается, но вопрос без подтверждённых страниц не оценивается."""
        case = Case("delonghi", "example", Query("съёмный блок"), frozenset(),
                    "needs_clarification")
        self.assertEqual(_metrics([], [], case, frozenset(), frozenset(), release()), {})


if __name__ == "__main__":
    unittest.main()
