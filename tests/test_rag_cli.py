"""Сквозные проверки терминала на небольшом корпусе и управляемом генераторе."""

import json
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from test_rag_pipeline import StubRetriever, fake_context

from yearproj import cli as run_text_rag
from yearproj.generation.rag_generation import Generation, GeneratorError
from yearproj.retrieval.staged_retrieval import Query


class TestPreparation(unittest.TestCase):
    def test_prepare_uses_terminal_defaults(self):
        with (
            TemporaryDirectory() as folder,
            patch.object(run_text_rag, "MVP_DATA", Path(folder)),
            patch("yearproj.corpus_rag.export_chunks", return_value=10077) as export,
            patch("yearproj.corpus_release_audit.materialize") as snapshot,
            redirect_stdout(StringIO()),
        ):
            self.assertEqual(run_text_rag.main(["--prepare"]), 0)
            export.assert_called_once_with(Path(folder) / "chunks.jsonl")
            snapshot.assert_called_once_with(
                run_text_rag.CORPUS_DIR, "v2_3", Path(folder) / "e7"
            )

    def test_gold_mode_uses_approved_questions(self):
        from argparse import Namespace

        cases = list(run_text_rag._cases(Namespace(case_set="gold")))
        self.assertEqual(len({case[0] for case in cases}), 15)
        self.assertTrue(all(qid == str(ref["q_id"]) for qid, _, ref in cases))


class TerminalGenerator:
    model_id = "test-terminal-model"

    def count_messages(self, system, user):
        return len(system.split()) + len(user.split())

    def generate_scoped(self, system, user, *, max_tokens, citation_ids):
        return Generation(
            json.dumps(
                {
                    "status": "answered",
                    "claims": [
                        {
                            "text": "Удерживайте клавишу 4 секунды.",
                            "citations": [citation_ids[0]],
                        }
                    ],
                    "reason": None,
                }
            ),
            input_tokens=100,
            output_tokens=15,
        )


class TestTerminalRag(unittest.TestCase):
    def setUp(self):
        cleanup = self.enterContext(ExitStack())
        self.folder = Path(cleanup.enter_context(TemporaryDirectory()))
        self.chunks = self.folder / "chunks.jsonl"
        self.chunks.touch()
        self.builder = fake_context("Удерживайте клавишу 4 секунды.")
        self.retriever = StubRetriever()
        self.load = cleanup.enter_context(
            patch.object(
                run_text_rag.RetrievalBackend, "load", return_value=self.retriever
            )
        )
        self.build = cleanup.enter_context(
            patch.object(
                run_text_rag.ContextBuilder, "from_export", return_value=self.builder
            )
        )
        self.generator = TerminalGenerator()
        self.backend = cleanup.enter_context(
            patch.object(run_text_rag, "LlamaCppGenerator", return_value=self.generator)
        )
        cleanup.enter_context(
            patch.object(run_text_rag, "_cases", side_effect=AssertionError)
        )
        self.stdout, self.stderr = StringIO(), StringIO()
        cleanup.enter_context(redirect_stdout(self.stdout))
        cleanup.enter_context(redirect_stderr(self.stderr))

    def run_cli(self, *args):
        return run_text_rag.main(["--chunks", str(self.chunks), "--strict", *args])

    def test_one_shot_displays_validated_sources_and_diagnostics(self):
        with patch.object(
            self.retriever, "search", wraps=self.retriever.search
        ) as search:
            code = self.run_cli(
                "--question",
                "Как нажимать клавишу?",
                "--verbose",
                "--brand",
                "ACME",
                "--category",
                "печь",
                "--model",
                "A100",
            )
        self.assertEqual(code, 0)
        search.assert_called_once_with(
            Query("Как нажимать клавишу?", "ACME", "печь", "A100"), top_k=10
        )
        text = self.stdout.getvalue()
        for fragment in (
            "Статус — answered",
            "4 секунды",
            "MAN-1, физ. стр. 1",
            "https://example.com/a.pdf",
            "Query",
            "Context Builder",
            "test-terminal-model",
            "fragments-minimal-v2",
            "Сырой ответ",
            "Validation",
            "Citation Resolution",
            "Время по этапам",
        ):
            self.assertIn(fragment, text)
        self.assertNotIn("reference_answer", text)

    def test_interactive_reuses_components_and_saves_jsonl(self):
        path = self.folder / "out" / "session.jsonl"
        with patch("sys.stdin", StringIO("Первый вопрос?\n\n Второй вопрос? \n")):
            code = self.run_cli("--interactive", "--json", "--output", str(path))
        self.assertEqual(code, 0)
        self.load.assert_called_once()
        self.build.assert_called_once()
        self.backend.assert_called_once()
        self.assertEqual(self.stdout.getvalue(), path.read_text(encoding="utf-8"))
        rows = [json.loads(line) for line in self.stdout.getvalue().splitlines()]
        self.assertEqual(
            [r["question"] for r in rows], ["Первый вопрос?", "Второй вопрос?"]
        )
        for row in rows:
            self.assertEqual(row["query"]["model"], "")
            self.assertNotIn("reference_answer", row)
            self.assertEqual(row["hits"][0]["page_num"], 1)
            self.assertTrue(row["evidence_fragments"])

    def test_technical_failure_returns_nonzero_without_fake_answer(self):
        with patch.object(
            self.generator,
            "generate_scoped",
            side_effect=GeneratorError("Сервер недоступен"),
        ):
            code = self.run_cli("--question", "Вопрос", "--json")
        self.assertEqual(code, 2)
        row = json.loads(self.stdout.getvalue())
        self.assertIsNone(row["response"])
        self.assertEqual(row["technical_error"]["type"], "generator_error")
        self.assertIn("total", row["timings_ms"])

    def test_no_evidence_returns_content_refusal_without_generator(self):
        self.retriever.hits = ()
        with patch.object(
            self.generator, "generate_scoped", side_effect=AssertionError
        ):
            code = self.run_cli("--question", "Вопрос вне корпуса", "--json")
        self.assertEqual(code, 0)
        row = json.loads(self.stdout.getvalue())
        self.assertEqual(row["response"]["status"], "insufficient_evidence")
        self.assertFalse(row["response"]["claims"])
        self.assertIsNone(row["technical_error"])
