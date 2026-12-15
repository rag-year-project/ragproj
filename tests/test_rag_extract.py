"""Проверить, что модель выбирает только допустимый дословный фрагмент."""

import json
import unittest

from yearproj.generation.rag_extract import CitedExtractGenerator
from yearproj.generation.rag_generation import Generation, GeneratorError


class ChoiceBackend:
    model_id = "test-choice"

    def __init__(self, pick):
        self.pick = pick

    def count_messages(self, system, user):
        return len(user)

    def generate(self, system, user, *, max_tokens):
        self.payload = json.loads(user)
        return Generation(json.dumps({"pick": self.pick}), 33, 8)


def user_input():
    own = "Молотый кофе можно использовать в этом режиме."
    other = "Молотый кофе для второй модели не подходит."
    combined = own + " " + other
    row = {
        "source_text": combined,
        "sources": [
            ["req:E1.1", "MAN-1", 1, "A", "unverified", "page_text"],
            ["req:E1.2", "MAN-2", 1, "B", "unverified", "page_text"],
        ],
        "source_spans": {
            "req:E1.1": [0, len(own)],
            "req:E1.2": [len(own) + 1, len(combined)],
        },
    }
    return json.dumps({"question": "Можно ли использовать молотый кофе?"}) + (
        "\nEvidence records (JSONL):\n" + json.dumps(row)
    )


class ExtractTest(unittest.TestCase):
    def test_picked_span_uses_its_own_reference(self):
        backend = ChoiceBackend(1)
        output = CitedExtractGenerator(backend).generate(
            "", user_input(), max_tokens=60
        )
        body = json.loads(output.text)
        (citation,) = body["claims"][0]["citations"]
        options = {
            "req:E1.1": "Молотый кофе можно использовать в этом режиме.",
            "req:E1.2": "Молотый кофе для второй модели не подходит.",
        }
        self.assertEqual(options[citation["id"]], citation["quote"])
        self.assertEqual(body["claims"][0]["text"], citation["quote"])
        self.assertEqual(json.loads(output.raw_text), {"pick": 1})

    def test_zero_and_invalid_choices_remain_distinct(self):
        response = CitedExtractGenerator(ChoiceBackend(0)).generate(
            "", user_input(), max_tokens=60
        )
        self.assertEqual(json.loads(response.text)["status"], "insufficient_evidence")
        with self.assertRaises(GeneratorError):
            CitedExtractGenerator(ChoiceBackend(8)).generate(
                "", user_input(), max_tokens=60
            )

    def test_empty_catalog_does_not_call_model(self):
        backend = ChoiceBackend(8)
        generator = CitedExtractGenerator(backend)
        empty = (
            json.dumps({"question": "Как включить функцию?"})
            + "\nEvidence records (JSONL):\n"
        )
        actual = generator.generate("", empty, max_tokens=60)
        self.assertEqual(json.loads(actual.text)["status"], "insufficient_evidence")
        self.assertEqual(actual.shown_contexts, ())
        self.assertFalse(hasattr(backend, "payload"))
