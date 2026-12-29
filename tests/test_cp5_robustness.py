import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from yearproj.cp5.robustness import cases, search
from yearproj.retrieval.staged_retrieval import Query, SearchPlan


def _result(scope, doc, pages=()):
    return SimpleNamespace(
        scope=frozenset(scope),
        effective_page_scope=frozenset(scope),
        manuals=[SimpleNamespace(doc_id=doc)],
        pages=[SimpleNamespace(doc_id=doc, page_num=page) for page in pages],
        fallback=False,
        model_status="unresolved",
    )


class RoutingRobustnessTests(unittest.TestCase):
    def test_global_pass_ignores_brand_and_category_but_keeps_model(self):
        lexical = Mock()
        lexical.search.side_effect = [
            _result(["MAN-1"], "MAN-1", [2, 4]),
            _result(["MAN-1", "MAN-2"], "MAN-2", [5, 6]),
        ]
        engine = SimpleNamespace(lexical=lexical, plan=SearchPlan(mode="hard"))
        results = search(engine, Query("Цвет индикатора", "Brand", "Category", "Model"))
        global_query, global_plan = lexical.search.call_args.args
        self.assertEqual(global_query, Query("Цвет индикатора", model="Model"))
        self.assertFalse(global_plan.restrict_context)
        self.assertTrue(global_plan.limit_eligible)
        self.assertEqual(global_plan.mode, "soft")
        soft = results["soft_fallback"]
        self.assertTrue(soft["fallback"])
        self.assertEqual(soft["scope"], ["MAN-1", "MAN-2"])
        self.assertEqual(soft["hits"][0], {"doc_id": "MAN-2", "page_num": 5})

    def test_no_disagreement_keeps_routed_pages(self):
        lexical = Mock()
        lexical.search.side_effect = [
            _result(["MAN-1"], "MAN-1", [2]),
            _result(["MAN-1", "MAN-2"], "MAN-1", [5]),
        ]
        engine = SimpleNamespace(lexical=lexical, plan=SearchPlan(mode="hard"))
        result = search(engine, Query("Управление", brand="X"))
        self.assertFalse(result["soft_fallback"]["fallback"])
        self.assertEqual(result["soft_fallback"]["hits"], result["hard"]["hits"])
        self.assertEqual(result["soft_fallback"]["scope"], ["MAN-1"])

    def test_only_applicable_stress_cases_are_added(self):
        profiles = {
            "MAN-1": {"brand": "B1", "category": "cat1", "eligible_for_index": True},
            "MAN-2": {"brand": "B1", "category": "cat2", "eligible_for_index": True},
            "MAN-3": {"brand": "B2", "category": "cat1", "eligible_for_index": True},
            "MAN-4": {"brand": "B2", "category": "cat2", "eligible_for_index": True},
            "MAN-5": {"brand": "B1", "category": "cat1", "eligible_for_index": True},
        }
        release = SimpleNamespace(
            profiles=profiles,
            model_keys={
                "model12": [{"doc_id": "MAN-1", "status": "documented_scope"}],
                "family34": [
                    {"doc_id": "MAN-1", "status": "documented_scope"},
                    {"doc_id": "MAN-5", "status": "documented_scope"},
                ],
            },
        )
        row = {
            "doc_id": "MAN-1",
            "id": "test",
            "question": "Что на рисунке B1 model12?",
            "evidence_sets": [
                [
                    {"doc_id": "MAN-1", "page_num": 1},
                    {"doc_id": "MAN-1", "page_num": 2},
                ]
            ],
        }
        results = cases([row], release)
        self.assertTrue(all(len(entries) == 1 for entries in results.values()))
        stress = {variant: entries[0].stress for variant, entries in results.items()}
        self.assertEqual(stress["wrong_brand"].brand, "B2")
        self.assertEqual(stress["wrong_brand"].category, "cat1")
        self.assertEqual(stress["wrong_category"].category, "cat2")
        self.assertEqual(stress["wrong_category"].brand, "B1")
        self.assertEqual(stress["omitted_model"].model, "")
        self.assertNotIn("model12", stress["omitted_model"].text)
        self.assertEqual(stress["ambiguous_model"].model, "family34")
        self.assertEqual(stress["conflicting_metadata"].model, "model12")
        self.assertEqual(stress["imprecise_text"].text, "Что в тексте model12?")
        self.assertEqual(stress["clean"], stress["multi_page"])


if __name__ == "__main__":
    unittest.main()
