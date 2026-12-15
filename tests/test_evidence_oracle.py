"""Проверка точных интервалов и изоляции диагностического контекста."""

import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from yearproj.context.context_builder import ContextBuilder, EvidenceBudgetError
from yearproj.corpus.corpus_loader import Page
from yearproj.evaluation.evidence_oracle import load_evidence_oracles
from yearproj.generation.rag_generation import Generation
from yearproj.pipeline.rag_pipeline import RAGPipeline
from yearproj.retrieval.staged_retrieval import Query

TEXT = "Hold for four seconds. Ignore this unselected sentence."
EXCERPT = "Hold for four seconds."
PDF_SHA = sha256(b"pdf").hexdigest()


class EvidenceOracleTest(unittest.TestCase):
    def setUp(self):
        data = SimpleNamespace(
            source={("MAN-1", 1): Page("MAN-1", 1, TEXT, "p1")},
            evidence_text=lambda *_: TEXT,
        )
        self.builder = ContextBuilder(
            data,
            {"MAN-1": {"sha256": PDF_SHA, "filename": "manual.pdf", "model": "A100"}},
            [],
            corpus_revision="test",
        )
        self.catalog = {
            "version": 1,
            "corpus_revision": "test",
            "cases": {
                "1": {
                    "textual_scope": "sufficient_for_target_manual",
                    "limitations": [],
                    "spans": [
                        {
                            "doc_id": "MAN-1",
                            "page_num": 1,
                            "page_id": "p1",
                            "start_char": 0,
                            "end_char": len(EXCERPT),
                            "pdf_sha256": PDF_SHA,
                            "text_sha256": sha256(EXCERPT.encode()).hexdigest(),
                            "pdf_check": "native_layout_checked",
                        }
                    ],
                }
            },
        }
        sandbox = TemporaryDirectory()
        self.addCleanup(sandbox.cleanup)
        self.root = Path(sandbox.name)
        (self.root / "manual.pdf").write_bytes(b"pdf")

    def load(self):
        catalog = self.root / "catalog.json"
        catalog.write_text(json.dumps(self.catalog), encoding="utf-8")
        return load_evidence_oracles(catalog, self.builder, pdf_root=self.root)["1"]

    def test_fixed_context_and_full_budget_requirement(self):
        oracle = self.load()
        query = Query("How long do I hold it?")
        hits = oracle.search(query).hits
        actual = oracle.builder.build(query, hits, citation_format="fragments")
        self.assertEqual(
            [item.text for item in actual.fragment_citations().values()], [EXCERPT]
        )
        with self.assertRaises(EvidenceBudgetError):
            oracle.builder.build(query, hits, token_budget=1)

    def test_rejects_changed_interval_pdf_and_reference_answer(self):
        fields = self.catalog["cases"]["1"]
        span = fields["spans"][0]
        span["end_char"] -= 1
        with self.assertRaisesRegex(ValueError, "text checksum"):
            self.load()
        span["end_char"] += 1
        fields["reference_answer"] = "UNSEEN REFERENCE"
        with self.assertRaisesRegex(ValueError, "case"):
            self.load()
        del fields["reference_answer"]
        (self.root / "manual.pdf").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "PDF checksum"):
            self.load()

    def test_only_selected_source_reaches_generator(self):
        oracle = self.load()

        class CapturingGenerator:
            model_id = "fixture"

            def count_messages(self, system, user):
                return len(system) + len(user)

            def generate(self, system, user, *, max_tokens):
                self.sent = user
                return Generation(
                    '{"status":"insufficient_evidence","claims":[],"reason":"insufficient_support"}'
                )

        generator = CapturingGenerator()
        pipeline = RAGPipeline(
            oracle,
            oracle.builder,
            generator,
            prompt_version="fragments-minimal-v2",
        )
        result = pipeline.answer(Query("How long do I hold it?"))
        self.assertIn(EXCERPT, generator.sent)
        self.assertNotIn("unselected sentence", generator.sent)
        self.assertNotIn("limitations", generator.sent)
        self.assertEqual(result.response.status, "insufficient_evidence")
