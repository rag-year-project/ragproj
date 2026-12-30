import json
import unittest
from unittest.mock import patch

from yearproj.cp5.vlm import Generator
from yearproj.generation.rag_generation import GeneratorError

_QUESTION = "Какое напряжение указано на схеме?"
_TEXT = {"id": "E1", "kind": "text", "doc_id": "MAN-1", "page_num": 2, "text": "24 В"}
_IMAGE = {
    "id": "E2",
    "kind": "page",
    "doc_id": "MAN-6",
    "page_num": 5,
    "image_url": "data:image/jpeg;base64,/9j/2Q==",
}
_CROP = {**_IMAGE, "id": "E3", "kind": "crop", "page_num": 6}
_ANSWER = {
    "status": "answered",
    "claims": [
        {
            "text": "24 В",
            "citations": [{"id": "E1", "quote": "24 В"}, {"id": "E2", "quote": ""}],
        }
    ],
    "clarification": "",
    "reason": "",
}


def _reply(data=_ANSWER, *, finish="stop", prompt=950, completion=33):
    return {
        "choices": [
            {"message": {"content": json.dumps(data)}, "finish_reason": finish}
        ],
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion},
    }


class VlmTests(unittest.TestCase):
    def test_multimodal_payload_and_scoped_schema(self):
        generator = Generator()
        with patch.object(
            generator._client,
            "_post",
            side_effect=[(200, {"input_tokens": 950}), (200, _reply())],
        ) as post:
            answer = generator.generate(_QUESTION, [_TEXT, _IMAGE, _CROP])
        self.assertEqual(answer, _ANSWER)
        ((count_path, count_request), _), ((generate_path, payload), _) = (
            post.call_args_list
        )
        self.assertEqual(count_path, "/v1/chat/completions/input_tokens")
        self.assertEqual(generate_path, "/v1/chat/completions")
        self.assertEqual(payload, count_request)
        user = payload["messages"][1]["content"]
        self.assertIn(_QUESTION, user[0]["text"])
        self.assertIn(_TEXT["text"], user[1]["text"])
        self.assertIn("[E2]", user[2]["text"])
        self.assertEqual(user[3]["image_url"]["url"], _IMAGE["image_url"])
        self.assertIn("[E3]", user[4]["text"])
        self.assertEqual(user[5]["image_url"]["url"], _CROP["image_url"])
        schema = payload["response_format"]["schema"]
        citation = schema["oneOf"][0]["properties"]["claims"]["items"]["properties"][
            "citations"
        ]
        text, visual = citation["items"]["oneOf"]
        self.assertEqual(text["properties"]["id"]["enum"], ["E1"])
        self.assertEqual(visual["properties"]["id"]["enum"], ["E2", "E3"])
        self.assertEqual(visual["properties"]["quote"]["enum"], [""])
        self.assertEqual(generator.last_usage["shown_evidence_ids"], ["E1", "E2", "E3"])
        self.assertEqual(generator.last_usage["input_tokens_preflight"], 950)
        self.assertEqual(generator.last_usage["completion_tokens"], 33)

    def test_context_limit_keeps_the_ablation_fixed(self):
        generator = Generator(context_tokens=100, max_tokens=20)
        with (
            patch.object(
                generator._client, "_post", return_value=(200, {"input_tokens": 81})
            ) as post,
            self.assertRaisesRegex(ValueError, "Контекст CP5 превышен"),
        ):
            generator.generate(_QUESTION, [_TEXT, _IMAGE])
        self.assertEqual(post.call_count, 1)
        self.assertEqual(generator.last_usage["shown_evidence_ids"], [])
        self.assertEqual(generator.last_usage["input_tokens_preflight"], 81)

    def test_empty_evidence_does_not_call_server(self):
        generator = Generator()
        with patch.object(generator._client, "_post") as post:
            result = generator.generate(_QUESTION, [])
        post.assert_not_called()
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(result["claims"], [])

    def test_remote_and_non_jpeg_sources_are_rejected(self):
        generator = Generator()
        for uri in ("https://example.com/image.jpg", "data:image/jpeg;base64,YQ=="):
            with (
                self.subTest(uri=uri),
                patch.object(generator._client, "_post") as post,
            ):
                with self.assertRaises(ValueError):
                    generator.generate(_QUESTION, [{**_IMAGE, "image_url": uri}])
                post.assert_not_called()

    def test_invalid_claims_and_truncated_generations_are_technical_errors(self):
        generator = Generator()
        bad_url = {
            **_ANSWER,
            "claims": [{"text": "24 В", "citations": [{"id": "E4", "quote": ""}]}],
        }
        bad_quote = {
            **_ANSWER,
            "claims": [{"text": "24 В", "citations": [{"id": "E2", "quote": "24 В"}]}],
        }
        for reply, error_kind in (
            (_reply(bad_url), "invalid_response"),
            (_reply(bad_quote), "invalid_response"),
            (_reply(finish="length"), "truncated"),
            (_reply(prompt=4097), "context_overflow"),
        ):
            with (
                self.subTest(reply=reply),
                patch.object(
                    generator._client,
                    "_post",
                    side_effect=[(200, {"input_tokens": 950}), (200, reply)],
                ),
            ):
                with self.assertRaises(GeneratorError) as raised:
                    generator.generate(_QUESTION, [_TEXT, _IMAGE])
                self.assertEqual(raised.exception.kind, error_kind)
                self.assertIn("generation_ms", generator.last_usage)


if __name__ == "__main__":
    unittest.main()
