import unittest

from yearproj.corpus.semantic_expansion import Limits, PageVocabulary, limit_fragments


def form(term, *, ambiguous=False):
    return {
        "term": term,
        "ambiguous": ambiguous,
        "attested": True,
        "attested_categories": ["coffee"],
        "evidence_ids": ["citation"],
        "provenance": "corpus_v2",
    }


class TestPageVocabulary(unittest.TestCase):
    def setUp(self):
        self.lexicon = [
            {
                "concept_id": "brew_unit",
                "confidence": "high",
                "forms": {
                    "ru": [form("съёмный заварочный узел"), form("заварочный блок")],
                    "en": [form("brewing unit"), form("unit", ambiguous=True)],
                },
            }
        ]
        self.vocabulary = PageVocabulary(self.lexicon, Limits())

    def test_unicode_spans_and_bilingual_directions(self):
        source = (
            "СЪЕ\u0308МНЫЙ\u00a0ЗАВАРОЧНЫЙ УЗЕЛ находится под крышкой. B4 ≤ 150 мл."
        )
        added, rejected = self.vocabulary.candidates({"text": source}, "coffee", "ru")
        self.assertEqual(rejected, [])
        self.assertEqual(
            {item["text"] for item in added}, {"brewing unit", "заварочный блок"}
        )
        for item in added:
            self.assertEqual(source[slice(*item["source_span"])], item["matched_text"])
        source = "The BREWING unit sits below the lid. B4."
        added, _ = self.vocabulary.candidates({"text": source}, "coffee", "en")
        self.assertEqual({item["language"] for item in added}, {"ru"})
        self.assertEqual({item["kind"] for item in added}, {"bilingual"})

    def test_scope_word_boundaries_and_restrictions(self):
        for text, category, lang in (
            ("brewing unit", "other", "en"),
            ("prebrewing unit", "coffee", "en"),
            ("brewing unit", "coffee", "fr"),
        ):
            added, _ = self.vocabulary.candidates({"text": text}, category, lang)
            self.assertEqual(added, [])
        for text in (
            "Not equipped with a brewing unit.",
            "Warning: brewing unit is hot.",
            "Brewing unit isn't supplied.",
            "Brewing unit is absent.",
            "Important warning!\nBrewing unit may be removed.",
            "Applies to model ABC100.\nBrewing unit maintenance.",
            "brewing\n\nunit",
            "Unit.",
            "Заварочный блок доступен только в некоторых моделях.",
        ):
            added, rejected = self.vocabulary.candidates(
                {"text": text}, "coffee", "mixed"
            )
            self.assertEqual(added, [])
            self.assertTrue(rejected)

    def test_deduplication_and_shared_budget(self):
        limits = Limits(max_tokens=3, max_ratio=1, max_synonyms=1, max_concepts=1)
        candidates = [
            {"kind": "semantic", "concept_id": "brew", "text": "brew group"},
            {"kind": "semantic", "concept_id": "brew", "text": "brewing mechanism"},
            {"kind": "bilingual", "concept_id": "brew", "text": "заварочный узел"},
            {"kind": "section", "text": "Maintenance"},
            {"kind": "section", "text": "maintenance"},
        ]
        result = limit_fragments("Maintenance. Brewing unit B4.", candidates, limits)
        self.assertEqual([r["text"] for r in result], ["brew group"])
