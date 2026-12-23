"""Проверки локального адаптера генерации без модели и сетевого сервиса."""

import json
import unittest
from unittest.mock import patch

from yearproj.generation.rag_generation import (
    Generation,
    GeneratorError,
    LlamaCppGenerator,
)
from yearproj.pipeline.rag_pipeline import RESPONSE_SCHEMA, fragment_schema


class LlamaCppGeneratorTest(unittest.TestCase):
    def setUp(self):
        self.schema = {"type": "object", "properties": {"status": {"type": "string"}}}
        self.generator = LlamaCppGenerator(schema=self.schema)

    def reply(self, connection, status, body):
        response = (
            connection.return_value.getresponse.return_value.__enter__.return_value
        )
        response.status = status
        response.read.return_value = json.dumps(body).encode()

    @patch("yearproj.generation.rag_generation.HTTPConnection")
    def test_generation_sends_schema_and_returns_usage(self, connection):
        self.reply(
            connection,
            200,
            {
                "choices": [
                    {"message": {"content": '{"status":"ok"}'}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 31, "completion_tokens": 6},
            },
        )
        output = self.generator.generate("Система", "Вопрос", max_tokens=64)
        method, endpoint, raw, _ = connection.return_value.request.call_args.args
        self.assertEqual((method, endpoint), ("POST", "/v1/chat/completions"))
        request = json.loads(raw)
        self.assertEqual(request["max_tokens"], 64)
        self.assertEqual(
            request["response_format"], {"type": "json_schema", "schema": self.schema}
        )
        self.assertEqual(request["messages"][1], {"role": "user", "content": "Вопрос"})
        self.assertEqual(
            output, Generation('{"status":"ok"}', 31, 6, finish_reason="stop")
        )
        connection.return_value.close.assert_called_once()

    @patch("yearproj.generation.rag_generation.HTTPConnection")
    def test_token_count_uses_chat_template_endpoint(self, connection):
        self.reply(connection, 200, {"input_tokens": 42})
        self.assertEqual(self.generator.count_messages("Система", "Вопрос"), 42)
        endpoint = connection.return_value.request.call_args.args[1]
        self.assertEqual(endpoint, "/v1/chat/completions/input_tokens")
        self.reply(connection, 404, {})
        self.assertIsNone(self.generator.count_messages("Система", "Вопрос"))
        self.reply(connection, 200, {"input_tokens": True})
        with self.assertRaises(GeneratorError) as raised:
            self.generator.count_messages("Система", "Вопрос")
        self.assertEqual(raised.exception.kind, "invalid_response")

    @patch("yearproj.generation.rag_generation.HTTPConnection")
    def test_incomplete_output_and_timeout_are_technical_errors(self, connection):
        self.reply(
            connection,
            200,
            {"choices": [{"message": {"content": "{"}, "finish_reason": "length"}]},
        )
        with self.assertRaises(GeneratorError) as raised:
            self.generator.generate("Система", "Вопрос", max_tokens=3)
        self.assertEqual(raised.exception.kind, "truncated")
        self.assertEqual(raised.exception.partial.finish_reason, "length")
        self.assertEqual(raised.exception.partial.text, "{")
        connection.return_value.request.side_effect = TimeoutError()
        with self.assertRaises(GeneratorError) as raised:
            self.generator.generate("Система", "Вопрос", max_tokens=64)
        self.assertEqual(raised.exception.kind, "timeout")

    @patch("yearproj.generation.rag_generation.HTTPConnection")
    def test_docker_service_host_requires_explicit_opt_in(self, connection):
        url = "http://llama:18081"
        with self.assertRaises(ValueError):
            LlamaCppGenerator(base_url=url)
        self.reply(connection, 200, {"input_tokens": 42})
        generator = LlamaCppGenerator(base_url=url, allow_docker_host=True)
        self.assertEqual(generator.count_messages("Система", "Вопрос"), 42)
        self.assertEqual(connection.call_args.args[:2], ("llama", 18081))
        with self.assertRaises(ValueError):
            LlamaCppGenerator(base_url="http://example.org", allow_docker_host=True)

    def test_remote_and_invalid_generation_args_are_rejected(self):
        for url in (
            "https://example.org",
            "http://127.0.0.1@host",
            "http://localhost/api",
        ):
            with self.subTest(url=url), self.assertRaises(ValueError):
                LlamaCppGenerator(url)
        for budget in (0, -1, True):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                self.generator.generate("Система", "Вопрос", max_tokens=budget)

    @patch("yearproj.generation.rag_generation.HTTPConnection")
    def test_scoped_schema_uses_only_current_ids_and_free_omits_constraints(
        self, connection
    ):
        self.reply(
            connection,
            200,
            {"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}]},
        )
        scoped = LlamaCppGenerator(schema=RESPONSE_SCHEMA, decoding="scoped")
        for expected in ("first:E1.1", "second:E1.1"):
            scoped.generate_scoped(
                "system", "user", max_tokens=64, citation_ids=(expected,)
            )
            request = json.loads(connection.return_value.request.call_args.args[2])
            claims = request["response_format"]["schema"]["properties"]["claims"]
            cite = claims["items"]["properties"]["citations"]["items"]["properties"]
            self.assertEqual(cite["id"], {"type": "string", "enum": [expected]})
        original = RESPONSE_SCHEMA["properties"]["claims"]["items"]["properties"]
        self.assertNotIn("enum", original["citations"]["items"]["properties"]["id"])

        LlamaCppGenerator(decoding="free").generate("system", "user", max_tokens=64)
        request = json.loads(connection.return_value.request.call_args.args[2])
        self.assertNotIn("response_format", request)

    @patch("yearproj.generation.rag_generation.HTTPConnection")
    def test_tagged_schema_constrains_status_and_current_fragment_ids(self, connection):
        self.reply(
            connection,
            200,
            {"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}]},
        )
        original = fragment_schema(id_only=True)
        backend = LlamaCppGenerator(schema=original, decoding="tagged")
        for identifiers in (("first:F1", "first:F2"), ("second:F1",), ()):
            with self.subTest(identifiers=identifiers):
                backend.generate_scoped(
                    "s", "u", max_tokens=64, citation_ids=identifiers
                )
                request = json.loads(connection.return_value.request.call_args.args[2])
                branches = {
                    p["status"]["const"]: p
                    for branch in request["response_format"]["schema"]["oneOf"]
                    for p in (branch["properties"],)
                }
                self.assertEqual(
                    branches["needs_clarification"]["claims"]["maxItems"], 0
                )
                self.assertIn(
                    "pattern", branches["needs_clarification"]["clarification"]
                )
                self.assertEqual(
                    branches["insufficient_evidence"]["clarification"], {"type": "null"}
                )
                if identifiers:
                    answered = branches["answered"]
                    self.assertEqual(answered["claims"]["minItems"], 1)
                    self.assertEqual(answered["clarification"], {"type": "null"})
                    self.assertEqual(answered["reason"], {"type": "null"})
                    cite = answered["claims"]["items"]["properties"]["citations"][
                        "items"
                    ]
                    self.assertEqual(
                        cite["properties"]["id"]["enum"], list(identifiers)
                    )
                    self.assertNotIn(None, branches["partial"]["reason"]["enum"])
                else:
                    self.assertNotIn("answered", branches)
                    self.assertNotIn("partial", branches)
        self.assertNotIn("oneOf", original)

    @patch("yearproj.generation.rag_generation.HTTPConnection")
    def test_minimal_tagged_ids_are_strings_and_clarification_reason_is_actionable(
        self, connection
    ):
        self.reply(
            connection,
            200,
            {"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}]},
        )
        schema = fragment_schema(id_only=True, minimal=True)
        backend = LlamaCppGenerator(schema=schema, decoding="tagged")
        backend.generate_scoped("s", "u", max_tokens=64, citation_ids=("scope:F1",))
        request = json.loads(connection.return_value.request.call_args.args[2])
        for variant in request["response_format"]["schema"]["oneOf"]:
            props = variant["properties"]
            self.assertNotIn("clarification", props)
            if props["status"]["const"] == "needs_clarification":
                self.assertNotIn("outside_corpus", props["reason"]["enum"])
            elif props["status"]["const"] == "answered":
                ids = props["claims"]["items"]["properties"]["citations"]["items"]
                self.assertEqual(ids, {"type": "string", "enum": ["scope:F1"]})
