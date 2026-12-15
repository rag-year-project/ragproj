"""Регрессии опциональных лексических функций."""

import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

from yearproj.corpus.corpus_loader import Document, Page
from yearproj.retrieval.lexical_preprocessing import TextFeatures, query_factors
from yearproj.retrieval.lexical_retrieval import BM25Retriever
from yearproj.retrieval.retrieval_context import (
    Device,
    DeviceCatalog,
    load_devices,
    model_key,
)
from yearproj.retrieval.tfidf_retrieval import TfidfRetriever


class LexicalV2Tests(unittest.TestCase):
    def test_exact_model_and_ambiguity(self):
        good = Device("De'Longhi", "кофемашина", "A.100-S", (), "verified", True)
        invalid = Device("DeLonghi", "кофемашина", "A.100-G", (), "exclude_review", False)
        catalog = DeviceCatalog(
            {"MAN-1": good, "MAN-2": good, "MAN-3": invalid},
            {"a100s": frozenset({"MAN-1", "MAN-2"}), "a100g": frozenset({"MAN-3"})},
        )
        self.assertEqual(model_key("Ａ 100.S"), "a100s")
        self.assertEqual(catalog.identify("A-100.S", brand="De’Longhi"), {"MAN-1", "MAN-2"})
        self.assertFalse(catalog.identify("A-100.G"))
        self.assertFalse(catalog.identify("А-100.S"))
        self.assertIsNone(catalog.filter(category="Неизвестное устройство"))
        self.assertEqual(catalog.filter(brand="DELONGHI", category="Кофемашина"), {"MAN-1", "MAN-2"})

    def test_rejects_outdated_metadata_links(self):
        with tempfile.TemporaryDirectory() as td:
            metadata, keys = (Path(td) / name for name in ("meta.json", "keys.json"))
            metadata.write_text(json.dumps([dict(doc_id="MAN-1", brand="A", brand_key="a", category="Утюг",
                model="A1000", verified_aliases=[], physical_page_count=1, source_status="verified",
                usable_as_filter=True, model_keys=["a1000"])]))
            keys.write_text('{"a1000": ["MAN-2"]}')
            with self.assertRaisesRegex(ValueError, "расходятся"):
                load_devices(metadata, keys, {"MAN-1": Document("MAN-1", 1)})

    def test_morphology_preserves_codes_units_and_negation(self):
        visited = []
        def lemma(word):
            visited.append(word)
            return "уход"
        features = TextFeatures(technical=True, fold_yo=True, drop_stops=True, morphology=lemma)
        self.assertEqual(features("В поддёне не F.49, ЕСAM220.60.B и 230 В, 1,5 мл"),
                         ["уход", "не", "f49", "ecam22060b", "230", "единицав", "1.5", "мл"])
        self.assertEqual(visited, ["поддене"])
        self.assertEqual(query_factors(["f49", "w:чистка~поддон", "поддон"]),
                         {"f49": 1.5, "w:чистка~поддон": 1.25})

    def test_weighted_scores_and_filtered_baseline(self):
        pages = [Page("MAN-1", 1, "alpha"), Page("MAN-2", 1, "beta"), Page("MAN-3", 1, "gamma")]
        tfidf = TfidfRetriever(pages)
        for model in (tfidf, BM25Retriever(pages)):
            default = model.search("alpha beta")
            weighted = model.search("alpha beta", term_weights={"alpha": 2, "beta": .5})
            self.assertEqual([hit.doc_id for hit in weighted[:2]], ["MAN-1", "MAN-2"])
            self.assertAlmostEqual(weighted[0].score / weighted[1].score, 4.0)
            selected = model.search("alpha beta", allowed_docs=frozenset({"MAN-2"}))
            self.assertEqual(selected[0].score, default[1].score)
            with self.assertRaises(ValueError):
                model.search("alpha", term_weights={"alpha": float("nan")})
        self.assertAlmostEqual(tfidf.search("alpha beta", term_weights={"alpha": 2, "beta": .5})[0].score,
                               2 / math.hypot(2, .5))
        self.assertAlmostEqual(tfidf.search("alpha", term_weights={"beta": .5})[0].score,
                               1 / math.hypot(1, .5))

    def test_query_context_is_separate_from_gold(self):
        source = Path(__file__).resolve().parents[1] / "data/meta/lexical_v2/query_context.csv"
        with source.open(encoding="utf-8", newline="") as handle:
            rows = {row["q_id"]: row for row in csv.DictReader(handle)}
        self.assertEqual(len(rows), 15)
        self.assertNotIn("doc_id", rows["1"])
        self.assertNotIn("target_pages", rows["1"])
        self.assertEqual(rows["14"]["annotation_status"], "unverified")
        self.assertEqual(rows["12"]["model_status"], "source_question_conflict")
        for num in ("7", "12"):
            for field in ("question_with_brand", "question_with_brand_category", "question_with_device"):
                self.assertEqual(rows[num][field], rows[num]["question_original"])
        for row in rows.values():
            self.assertTrue(row["question_with_brand"].endswith(row["question_original"]))
            self.assertNotIn(row["model"], row["question_with_brand"].removesuffix(row["question_original"]))
