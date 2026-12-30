import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock, patch

from yearproj.cp5 import full


class LauncherTest(unittest.TestCase):
    def test_plan(self):
        steps = list(full.plan(False))
        self.assertEqual(len({s.output for s in steps}), len(steps))
        searches = [s for s in steps if s.module == ".engine"]
        self.assertEqual(len(searches), 12)
        self.assertEqual(sum(s.module == ".fusion" for s in steps), 12)
        self.assertEqual(
            [s.output for s in steps if s.module == ".multimodal"],
            ["generation/" + v for v in ("A", "B", "C", "D1", "D2", "E")],
        )
        for s in steps:
            self.assertEqual(s.args.count("@"), 1)
            self.assertNotIn("--download", s.args)
            self.assertNotIn("--pilot", s.args)
            self.assertNotIn("--ids", s.args)
        for s in full.plan(True):
            if s.module == ".engine":
                self.assertIn("--pilot", s.args)
            if s.module == ".multimodal":
                self.assertEqual(s.args[-2:], ("--ids", "V084"))

    def test_resume_between_journal_and_rename(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        steps = [full.Step("table", "", ("@",))]
        self.enterContext(patch.object(full, "version", return_value="test"))
        self.enterContext(patch.object(full, "preflight"))
        self.enterContext(patch.object(full, "summarize"))
        command = self.enterContext(patch.object(full, "command"))
        command.side_effect = lambda args, _: Path(args[-1]).write_text("ready")
        with (
            patch.object(Path, "rename", side_effect=KeyboardInterrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            full.execute(root, steps, True, Mock())
        full.execute(root, steps, True, Mock())
        command.assert_called_once()
        self.assertEqual((root / "table").read_text(), "ready")

    def test_interruption_and_resumption(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        steps = [
            full.Step("input", "", ("@",)),
            full.Step("generation/B", ".multimodal", ("@",)),
            full.Step("final", "", ("@",)),
        ]
        events = []

        @contextmanager
        def server(*_):
            events.append("start")
            try:
                yield Mock(poll=lambda: None)
            finally:
                events.append("stop")

        def command(args, _log):
            p = Path(args[-1])
            if p.name == "B":
                events.append("B")
                if events.count("B") == 1:
                    raise KeyboardInterrupt
            else:
                events.append("cpu")
            p.write_text("test")

        for key, value in (
            ("command", command),
            ("preflight", Mock()),
            ("server", server),
            ("summarize", Mock()),
            ("version", lambda _: "test"),
        ):
            self.enterContext(patch.object(full, key, value))

        def execute():
            full.execute(root, steps, True, Mock())

        with self.assertRaises(KeyboardInterrupt):
            execute()
        execute()
        execute()
        self.assertEqual(
            events, ["cpu", "start", "B", "stop", "start", "B", "stop", "cpu"]
        )
        (root / "input").write_text("changed")
        with self.assertRaises(ValueError):
            execute()
