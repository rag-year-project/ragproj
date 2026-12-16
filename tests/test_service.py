"""Публичный контракт сервиса без сети и весов модели."""

import json
import os
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from test_rag_pipeline import StubRetriever, fake_context

from yearproj.config import RELEASE
from yearproj.context.context_builder import ContextBuilder
from yearproj.generation.rag_generation import (
    Generation,
    GeneratorError,
    LlamaCppGenerator,
)
from yearproj.pipeline.rag_pipeline import GenerationRunError
from yearproj.retrieval.rag_retrieval import RetrievalBackend
from yearproj.retrieval.staged_retrieval import Query
from yearproj.service import build_service

QUOTE = "Для запуска программы удерживайте клавишу 4 секунды."
QUERY = Query("Как долго удерживать клавишу?", "ACME", "печь", "A100")


def reply(status, reason=None, *, texts=()):
    """Подставить только вывод LLM, с ID из фактического контекста вопроса."""

    def generate(system, user, *, max_tokens, citation_ids):
        claims = [{"text": text, "citations": [citation_ids[0]]} for text in texts]
        return Generation(json.dumps(dict(status=status, reason=reason, claims=claims)))

    return generate


class TestService(unittest.TestCase):
    def setUp(self):
        self.builder = fake_context(QUOTE)
        self.retriever = StubRetriever()
        self.prepare = self.enterContext(patch("yearproj.service.prepare"))
        self.load = self.enterContext(
            patch.object(RetrievalBackend, "load", return_value=self.retriever)
        )
        self.build = self.enterContext(
            patch.object(ContextBuilder, "from_export", return_value=self.builder)
        )
        self.post = self.enterContext(
            patch.object(
                LlamaCppGenerator, "_post", return_value=(200, {"input_tokens": 40})
            )
        )
        self.enterContext(patch.dict(os.environ, YEARPROJ_CACHE="test-cache"))
        for key in ("LLAMA_URL", "LLAMA_MODEL", "RAG_TIMEOUT_SECONDS"):
            os.environ.pop(key, None)
        self.service = build_service()
        self.generate = self.enterContext(
            patch.object(
                self.service.pipeline.generator,
                "generate_scoped",
                side_effect=reply("answered", texts=(QUOTE,)),
            )
        )

    def test_answer_deduplicates_across_claims_and_serializes(self):
        self.generate.side_effect = reply(
            "answered", texts=(QUOTE, "Не отпускайте клавишу сразу.")
        )
        result = self.service.ask(QUERY)
        self.assertEqual(
            json.loads(json.dumps(result, allow_nan=False)),
            {
                "status": "answered",
                "answer": QUOTE
                + " [MAN-1, стр. 1]\nНе отпускайте клавишу сразу. [MAN-1, стр. 1]",
                "clarification": None,
                "visual_check_required": False,
                "sources": [
                    {
                        "doc_id": "MAN-1",
                        "page": 1,
                        "quote": QUOTE,
                        "url": "https://example.com/a.pdf",
                    }
                ],
            },
        )

    def test_partial_without_pdf_link(self):
        del self.builder.manifest["MAN-1"]["drive_url"]
        self.generate.side_effect = reply("partial", "visual_required", texts=(QUOTE,))
        result = self.service.ask(Query("Где клавиша на схеме?", model="A100"))
        self.assertEqual(result["status"], "partial")
        self.assertTrue(result["visual_check_required"])
        self.assertIn(QUOTE, result["answer"])
        self.assertEqual(
            result["sources"],
            [{"doc_id": "MAN-1", "page": 1, "quote": QUOTE, "url": None}],
        )

    def test_reuses_components_but_isolates_questions_and_results(self):
        first = self.service.ask(QUERY)
        first["sources"].clear()
        self.generate.side_effect = reply("needs_clarification", "model_unknown")
        second = self.service.ask(Query("Как это включить?"))
        self.assertEqual(second["status"], "needs_clarification")
        self.assertEqual(second["answer"], "")
        self.assertTrue(second["clarification"].endswith("?"))
        self.assertEqual(second["sources"], [])
        self.assertNotIn(QUERY.text, self.generate.call_args.args[1])
        a, b = self.generate.call_args_list
        self.assertNotEqual(a.kwargs["citation_ids"], b.kwargs["citation_ids"])
        self.generate.side_effect = reply("answered", texts=(QUOTE,))
        third = self.service.ask(QUERY)
        self.assertIsNone(third["clarification"])
        self.assertEqual(third["sources"][0]["quote"], QUOTE)
        self.prepare.assert_called_once_with(Path("test-cache") / RELEASE)
        self.load.assert_called_once()
        self.build.assert_called_once()
        self.assertEqual(self.generate.call_count, 3)

    def test_insufficient_evidence_without_generation(self):
        self.retriever.hits = ()
        result = self.service.ask(QUERY)
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertTrue(result["answer"])
        self.assertIsNone(result["clarification"])
        self.assertEqual(result["sources"], [])
        self.generate.assert_not_called()

    def test_broken_pipeline_cannot_publish_unsupported_answer(self):
        pipeline = self.service.pipeline
        trace = pipeline.answer(QUERY)
        for status in ("answered", "partial"):
            broken = replace(trace.response, status=status, claims=())
            with (
                self.subTest(status=status),
                patch.object(
                    pipeline, "answer", return_value=replace(trace, response=broken)
                ),
                self.assertRaises(ValueError),
            ):
                self.service.ask(QUERY)

    def test_connection_error_during_token_count(self):
        self.post.side_effect = GeneratorError("offline", kind="transport")
        with self.assertRaises(ConnectionError):
            self.service.ask(QUERY)
        self.generate.assert_not_called()

    def test_http_failure_does_not_hide_configuration_errors(self):
        for status, error in (
            (503, ConnectionError),
            (504, TimeoutError),
            (400, GeneratorError),
        ):
            self.post.return_value = (status, None)
            with self.subTest(status=status), self.assertRaises(error):
                self.service.ask(QUERY)

    def test_nested_failures_do_not_start_recovery(self):
        self.confirm_model()
        fallback = self.enterContext(
            patch.object(self.service.pipeline.extractive_fallback, "count_messages")
        )
        for cause, error in (
            (GeneratorError("timeout", kind="timeout"), TimeoutError),
            (TimeoutError(), TimeoutError),
            (GeneratorError("offline", kind="transport"), ConnectionError),
        ):
            self.generate.side_effect = cause
            with self.subTest(cause=cause), self.assertRaises(error) as raised:
                self.service.ask(QUERY)
            self.assertIsInstance(raised.exception.__cause__, GenerationRunError)
            self.assertIs(raised.exception.__cause__.cause, cause)
        self.assertEqual(self.generate.call_count, 3)
        fallback.assert_not_called()

    def confirm_model(self):
        run = replace(self.retriever.search(QUERY), model_status="confirmed")
        self.enterContext(patch.object(self.retriever, "search", return_value=run))

    def test_fallback_timeout_is_not_reported_as_lack_of_evidence(self):
        self.confirm_model()
        self.generate.side_effect = reply(
            "insufficient_evidence", "insufficient_support"
        )
        fallback = self.service.pipeline.extractive_fallback
        with patch.object(
            fallback, "generate", side_effect=GeneratorError("timeout", kind="timeout")
        ):
            with self.assertRaises(TimeoutError):
                self.service.ask(QUERY)

    def test_validated_extraction_still_recovers_partial_answer(self):
        self.confirm_model()
        self.generate.side_effect = reply(
            "insufficient_evidence", "insufficient_support"
        )
        fallback = self.service.pipeline.extractive_fallback
        with patch.object(
            fallback.backend, "generate", return_value=Generation('{"pick":1}')
        ):
            result = self.service.ask(Query("Как запустить программу?", model="A100"))
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["sources"][0]["quote"], QUOTE)

    def test_programming_errors_propagate(self):
        self.generate.side_effect = TypeError("bug")
        with self.assertRaisesRegex(TypeError, "bug"):
            self.service.ask(QUERY)

    def test_live_settings_apply_to_both_clients(self):
        self.assertEqual(self.service.pipeline.generator._timeout, 180)
        with patch.dict(
            os.environ,
            LLAMA_URL="http://localhost:19191",
            LLAMA_MODEL="local-7b",
            RAG_TIMEOUT_SECONDS="97.5",
            RAG_MODE="mock",
        ):
            pipeline = build_service().pipeline
        for client in (pipeline.generator, pipeline.extractive_fallback.backend):
            self.assertIsInstance(client, LlamaCppGenerator)
            self.assertEqual(client.model_id, "local-7b")
            self.assertEqual(
                (client._host, client._port, client._timeout),
                ("localhost", 19191, 97.5),
            )
