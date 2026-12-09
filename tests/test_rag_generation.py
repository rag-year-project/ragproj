"""Проверки локального адаптера генерации без модели и сетевого сервиса."""

import json
import unittest
from unittest.mock import patch

from yearproj.rag_generation import Generation, GeneratorError, LlamaCppGenerator
from yearproj.rag_pipeline import RESPONSE_SCHEMA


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

    @patch("yearproj.rag_generation.HTTPConnection")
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

    @patch("yearproj.rag_generation.HTTPConnection")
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

    @patch("yearproj.rag_generation.HTTPConnection")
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

    @patch("yearproj.rag_generation.HTTPConnection")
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
