import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from yearproj.cp5.inputs import read
from yearproj.cp5.multimodal import generate_resumable
from yearproj.cp5.vlm import ContextBudgetExceeded, Generator
from yearproj.generation.rag_generation import GeneratorError


def _trace(query_id, status):
    return {
        "id": query_id,
        "status": status,
        "answer": "",
        "claims": [],
        "citations": [],
    }


class GenerationResumeTest(unittest.TestCase):
    def setUp(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.output = Path(root) / "generation"
        self.records = [{"id": key} for key in ("first", "second", "third")]
        self.config = {"parameters": {"max_tokens": 384}}
        self.stdout = self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.stderr = self.enterContext(contextlib.redirect_stderr(io.StringIO()))
        self.answer = self.enterContext(patch("yearproj.cp5.multimodal.answer"))

    def generate(self):
        return generate_resumable(
            self.records, {}, Mock(), {}, self.output, self.config
        )

    def test_timeout_retries_only_uncompleted_items_and_saves_invalid_response(self):
        self.answer.side_effect = [
            _trace("first", "answered"),
            GeneratorError("timeout", kind="timeout"),
        ]
        self.assertEqual(self.generate(), 2)
        self.assertEqual(
            read(self.output / "trace.jsonl"), [_trace("first", "answered")]
        )
        error = read(self.output / "errors.jsonl")[0]
        self.assertEqual((error["id"], error["status"]), ("second", "timeout"))
        self.assertFalse((self.output / "answers.jsonl").exists())

        self.answer.reset_mock()
        self.answer.side_effect = [
            GeneratorError("invalid answer", kind="invalid_response"),
            _trace("third", "insufficient_evidence"),
        ]
        self.assertEqual(self.generate(), 0)
        self.assertEqual(
            [call.args[0]["id"] for call in self.answer.call_args_list],
            ["second", "third"],
        )
        self.assertEqual(
            read(self.output / "answers.jsonl"),
            [
                _trace("first", "answered"),
                _trace("second", "invalid_response"),
                _trace("third", "insufficient_evidence"),
            ],
        )
        self.assertIn("CP5 generation 1/3 saved", self.stdout.getvalue())
        self.assertIn("ETA 0s", self.stdout.getvalue())

        self.answer.reset_mock()
        self.assertEqual(self.generate(), 0)
        self.answer.assert_not_called()

    def test_interruption_and_torn_tail_keep_complete_records(self):
        self.answer.side_effect = [_trace("first", "answered"), KeyboardInterrupt()]
        with self.assertRaises(KeyboardInterrupt):
            self.generate()
        with (self.output / "trace.jsonl").open("ab") as stream:
            stream.write(b'{"id":"second","ans\xd0')
        self.answer.side_effect = [
            _trace("second", "partial"),
            _trace("third", "truncated"),
        ]
        self.assertEqual(self.generate(), 0)
        self.assertEqual(
            read(self.output / "trace.jsonl"),
            [
                _trace("first", "answered"),
                _trace("second", "partial"),
                _trace("third", "truncated"),
            ],
        )

    def test_config_change_does_not_modify_journal(self):
        self.answer.side_effect = [_trace("first", "answered"), KeyboardInterrupt()]
        with self.assertRaises(KeyboardInterrupt):
            self.generate()
        path = self.output / "trace.jsonl"
        before = path.read_bytes()
        self.config["parameters"]["max_tokens"] = 256
        self.answer.reset_mock()
        with self.assertRaisesRegex(ValueError, "Generation config changed"):
            self.generate()
        self.answer.assert_not_called()
        self.assertEqual(path.read_bytes(), before)

    def test_context_budget_exceeded_is_saved_without_retry(self):
        generator = Generator(context_tokens=128, max_tokens=32)
        evidence = [
            {"id": "E1", "kind": "text", "doc_id": "MAN-1", "page_num": 1, "text": "a"}
        ]
        with patch.object(
            generator, "_post", return_value={"input_tokens": 100}
        ) as post:
            with self.assertRaises(ValueError) as raised:
                generator.generate("q", evidence)
            self.assertIsInstance(raised.exception, ContextBudgetExceeded)
            self.answer.side_effect = lambda *_a, **_kw: generator.generate(
                "q", evidence
            )
            result = generate_resumable(
                self.records, {}, generator, {}, self.output, self.config
            )
        self.assertEqual(result, 0)
        self.assertEqual(
            [call.args[0] for call in post.call_args_list],
            ["/v1/chat/completions/input_tokens"] * 4,
        )
        self.assertEqual(
            [row["status"] for row in read(self.output / "answers.jsonl")],
            ["context_overflow"] * 3,
        )
        self.assertFalse((self.output / "errors.jsonl").exists())
