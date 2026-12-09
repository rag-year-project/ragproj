"""Проверка возобновляемой записи и целостности конфигурации."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    from rag_run_journal import RunJournal, runtime_identity
finally:
    sys.path.pop(0)


class JournalTest(unittest.TestCase):
    def test_resume_retains_completed_failures_and_rejects_changed_config(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "run.jsonl"
            config = {"model": "test", "inputs": {"archive": "a"}}
            failure = {"q_id": "1", "technical_error": {"type": "timeout"}}
            with RunJournal(path, config) as journal:
                journal.append(failure)
                with (
                    self.assertRaises(BlockingIOError),
                    RunJournal(path, config, resume=True),
                ):
                    self.fail("Второй писатель захватил журнал")
            old_contents = path.read_bytes()
            with path.open("ab") as stream:
                stream.write(b'{"q_id":')
            with RunJournal(path, config, resume=True) as journal:
                self.assertEqual(
                    journal.rows["1"]["technical_error"], failure["technical_error"]
                )
                self.assertEqual(path.read_bytes(), old_contents)
                journal.append({"q_id": "2", "response": "saved"})
            with (
                self.assertRaisesRegex(ValueError, "Конфигурация"),
                RunJournal(path, {**config, "model": "changed"}, resume=True),
            ):
                self.fail("Несовместимый запуск открыл журнал")
            with self.assertRaises(FileExistsError), RunJournal(path, config):
                self.fail("Существующий журнал был перезаписан")

    def test_resume_requires_pinned_runtime(self):
        with self.assertRaisesRegex(ValueError, "runtime-manifest"):
            runtime_identity(None, resume=True)
