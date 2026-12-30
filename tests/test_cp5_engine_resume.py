import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from yearproj.cp5.engine import build, main
from yearproj.cp5.inputs import digest, encode, read, write
from yearproj.cp5.multivector import Index


class EngineResumeTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.pages = {}
        self.vector = np.array([[1.0, 0.0]], np.float32)
        for i in range(5):
            pid = str(i)
            path = self.root / f"{pid}.png"
            with Image.new("RGB", (4, 4), (i, 0, 0)) as image:
                image.save(path)
            self.pages[pid] = {
                "doc_id": "doc",
                "page_num": i + 1,
                "page_id": pid,
                "image_path": path.name,
                "image_sha256": digest(path),
            }
        write(self.root / "index.jsonl", self.pages.values())
        write(
            self.root / "queries.jsonl",
            [
                {"id": q, "question": q, "allowed_docs": None, "top_k": 1}
                for q in ["first", "second"]
            ],
        )
        (self.root / "protocol.json").write_text(
            encode(
                {
                    "index_sha256": digest(self.root / "index.jsonl"),
                    "queries_sha256": digest(self.root / "queries.jsonl"),
                    "visual_manifest": "release",
                }
            ),
            encoding="utf-8",
        )

    def test_interrupted_index_resumes_after_last_committed_shard(self):
        path = self.root / "index"
        store = Index(path, {})
        seen_images = []

        def encode_one(images):
            (image,) = images
            i = image.getpixel((0, 0))[0]
            seen_images.append(i)
            if seen_images == [0, 1, 2, 3]:
                raise KeyboardInterrupt
            return [self.vector]

        encoder = Mock()
        encoder.images.side_effect = encode_one
        with self.assertRaises(KeyboardInterrupt):
            build(store, self.pages, encoder, self.root, batch=1, shard_pages=2)
        reopened = Index(path, {})
        self.assertEqual(reopened.ids, {"0", "1"})
        self.assertEqual(
            build(reopened, self.pages, encoder, self.root, batch=1, shard_pages=2),
            3,
        )
        self.assertEqual(seen_images, [0, 1, 2, 3, 2, 3, 4])
        self.assertEqual(len(list(path.glob("shard-*"))), 3)

    def test_main_reuses_saved_query_and_validates_completion(self):
        output = self.root / "out"
        argv = [
            "engine",
            "colpali",
            str(self.root),
            str(self.root / "index"),
            str(output),
            "--root",
            str(self.root),
            "--resume",
            "--shard-pages",
            "2",
        ]
        factory = Mock(model="test-model", revision="test-revision")
        encoder = factory.return_value
        encoder.model = factory.model
        encoder.revision = factory.revision
        encoder.parameters = {}
        encoder.images.side_effect = lambda images: [self.vector] * len(images)
        encoder.queries.side_effect = [[self.vector], KeyboardInterrupt, [self.vector]]
        fake_torch = Mock()
        fake_psutil = Mock()
        fake_psutil.Process.return_value.memory_info.return_value = Mock(
            rss=1, peak_wset=2
        )
        with (
            patch("sys.argv", argv),
            patch.dict("sys.modules", {"torch": fake_torch, "psutil": fake_psutil}),
            patch("yearproj.cp5.colpali.Encoder", factory),
            patch("yearproj.cp5.engine.version", return_value="1"),
            contextlib.redirect_stdout(io.StringIO()) as stdout,
        ):
            with self.assertRaises(KeyboardInterrupt):
                main()
            self.assertTrue((output / "checkpoints/0000.json").is_file())
            self.assertFalse((output / "hits.jsonl").exists())
            main()
            main()
            self.assertIn("Search 1/2", stdout.getvalue())
            self.assertIn("Search already complete", stdout.getvalue())
            self.assertEqual(factory.call_count, 2)
            self.assertEqual(encoder.images.call_count, 5)
            self.assertEqual(
                [call.args[0] for call in encoder.queries.call_args_list],
                [["first"], ["second"], ["second"]],
            )
            self.assertEqual(
                [row["id"] for row in read(output / "hits.jsonl")],
                ["first", "second"],
            )
            profile = json.loads((output / "profile.json").read_bytes())
            self.assertEqual(profile["reused_query_count"], 1)
            with (
                patch("sys.argv", [*argv, "--block", "4096"]),
                self.assertRaisesRegex(ValueError, "Resume settings changed"),
            ):
                main()
            (output / "hits.jsonl").write_text("corrupt", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                main()
