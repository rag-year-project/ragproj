import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from yearproj.cp5.multivector import Index, maxsim_reference


class MaxSimTests(unittest.TestCase):
    def test_windows_lock_retries_same_shard(self):
        error = PermissionError("locked")
        error.winerror = 5
        rename = Path.rename
        attempts = []

        def busy_once(src, dest):
            attempts.append((src, dest))
            if len(attempts) == 1:
                raise error
            return rename(src, dest)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = Index(root, {})
            with (
                patch.object(Path, "rename", busy_once),
                patch("yearproj.cp5.multivector.time.sleep") as wait,
            ):
                store.append(["a"], [np.ones((2, 3))])
            wait.assert_called_once_with(0.1)
            self.assertEqual(len(attempts), 2)
            self.assertEqual(attempts[0], attempts[1])
            reopened = Index(root, {})
            reopened.verify()
            self.assertEqual(reopened.ids, {"a"})

    def test_publish_errors_are_bounded(self):
        for code, retries in ((5, 15), (32, 15), (33, 15), (112, 0)):
            error = OSError("publish failed")
            error.winerror = code
            with tempfile.TemporaryDirectory() as tmp:
                store = Index(Path(tmp), {})
                with (
                    patch.object(Path, "rename", side_effect=error),
                    patch("yearproj.cp5.multivector.time.sleep") as wait,
                    patch("builtins.print"),
                    self.assertRaises(OSError),
                ):
                    store.append(["a"], [np.ones((2, 3))])
                self.assertEqual(wait.call_count, retries)
                self.assertFalse(store.ids)

    @unittest.skipUnless(os.environ.get("CP5_CHECK_CUDA") == "1", "opt-in CUDA check")
    def test_native_singleton_scores_match_cuda(self):
        import torch
        from transformers import ColPaliProcessor, ColQwen2Processor

        rng = np.random.default_rng(42)
        q = rng.normal(size=(11, 128)).astype(np.float32)
        pages = [rng.normal(size=(n, 128)).astype(np.float16) for n in (3, 32, 99)]
        ids = ["a", "b", "c"]
        with tempfile.TemporaryDirectory() as tmp:
            store = Index(Path(tmp), {"test": True})
            store.append(ids, pages)
            actual = dict(store.search(q, 3, device="cuda", block_size=17))
            for processor in (ColPaliProcessor, ColQwen2Processor):
                expected = processor.score_retrieval(
                    None,
                    [torch.from_numpy(q)],
                    [torch.from_numpy(p.astype(np.float32)) for p in pages],
                    batch_size=1,
                )
                np.testing.assert_allclose(
                    [actual[k] for k in ids], expected[0].numpy(), atol=1e-4, rtol=1e-6
                )

    def test_padding_does_not_change_negative_maximum(self):
        query = np.array([[1.0, 0.0], [1_000.0, 1_000.0], [0.0, 1.0]], dtype=np.float32)
        document = np.array([[-0.5, 0.25], [0.0, 0.0], [-1.0, 0.5]], dtype=np.float32)
        mask = np.array([True, False, True])
        self.assertEqual(
            maxsim_reference(query, document, query_mask=mask, document_mask=mask), 0.0
        )
        self.assertEqual(maxsim_reference(query[:1], document[:1]), -0.5)
        with self.assertRaisesRegex(ValueError, "at least one valid token"):
            maxsim_reference(query, document, document_mask=np.zeros(3, dtype=bool))
        with self.assertRaisesRegex(ValueError, "boolean array"):
            maxsim_reference(query, document, query_mask=np.ones(3, dtype=int))

    def test_block_search_matches_reference_and_filters_before_scoring(self):
        rng = np.random.default_rng(42)
        pages = [
            rng.normal(size=(size, 17)).astype(np.float32) for size in (2, 1, 21, 4, 17)
        ]
        query = rng.normal(size=(10, 17)).astype(np.float32)
        ids = ["MAN-2/2", "MAN-1/4", "MAN-2/1", "MAN-1/2", "MAN-3/1"]
        allowed = {"MAN-1/4", "MAN-2/1", "MAN-3/1", "absent"}
        with tempfile.TemporaryDirectory() as tmp:
            index = Index(Path(tmp), {"model": "fixture", "revision": "1"})
            index.append(ids[:3], pages[:3])
            index.append(ids[3:], pages[3:])
            for scope in (None, allowed):
                references = [
                    (page_id, maxsim_reference(query, matrix.astype(np.float16)))
                    for page_id, matrix in zip(ids, pages, strict=True)
                    if scope is None or page_id in scope
                ]
                references.sort(key=lambda hit: -hit[1])
                for block_size in (1, 3, 5, 128):
                    with self.subTest(scope=scope, block_size=block_size):
                        hits = index.search(
                            query, 100, allowed=scope, block_size=block_size
                        )
                        self.assertEqual(
                            [hit[0] for hit in hits], [hit[0] for hit in references]
                        )
                        np.testing.assert_allclose(
                            [hit[1] for hit in hits],
                            [hit[1] for hit in references],
                            atol=1e-5,
                            rtol=2e-6,
                        )

    def test_negative_scores_ties_and_no_matches(self):
        query = np.array([[1, 0]], dtype=np.float32)
        document = np.array([[-1, -2]], dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            index = Index(Path(tmp), {})
            self.assertEqual(index.search(query, 5), [])
            index.append(["z", "a"], [document, document])
            index.append(["x"], [np.array([[-2, 0]], dtype=np.float32)])
            self.assertEqual(index.search(query, 2), [("a", -1.0), ("z", -1.0)])
            self.assertEqual(index.search(query, 0), [])
            self.assertEqual(index.search(query, 10, set()), [])
            self.assertEqual(index.search(query, 10, {"other"}), [])
            with self.assertRaisesRegex(ValueError, "block_size"):
                index.search(query, 1, block_size=0)
            with self.assertRaisesRegex(ValueError, "dimension"):
                index.search(np.ones((1, 5), dtype=np.float32), 1)

    def test_shards_resume_and_ignore_incomplete_draft(self):
        matrix = np.ones((3, 4), dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            index = Index(root, {"test": 1})
            index.append(["first"], [matrix])
            draft = root / ".batch-interrupted"
            draft.mkdir()
            (draft / "vectors.npy").write_bytes(b"partial")
            resumed = Index(root, {"test": 1})
            self.assertEqual(resumed.ids, {"first"})
            with self.assertRaisesRegex(ValueError, "duplicate"):
                resumed.append(["first"], [matrix])
            with self.assertRaisesRegex(ValueError, "dimension"):
                resumed.append(["wrong"], [matrix[:, :3]])
            resumed.append(["second"], [matrix])
            self.assertEqual(index.ids, {"first"})
            with self.assertRaises(OSError):
                index.append(["stale"], [matrix])
            final = Index(root, {"test": 1})
            final.verify()
            self.assertEqual(final.ids, {"first", "second"})
            with self.assertRaisesRegex(ValueError, "identity"):
                Index(root, {"test": 2})

    def test_invalid_inputs_and_interrupted_append_publish_nothing(self):
        matrix = np.ones((2, 3), dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            index = Index(root, {})
            for invalid in (
                np.ones((0, 3)),
                np.ones((2, 0)),
                np.array([[np.inf, 0.0]]),
                np.array([[np.nan, 0.0]]),
                np.array([[1e5, 0.0]]),
            ):
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    index.append(["invalid"], [invalid])
            with (
                patch(
                    "yearproj.cp5.multivector._write_bytes",
                    side_effect=OSError("interrupted"),
                ),
                self.assertRaisesRegex(OSError, "interrupted"),
            ):
                index.append(["page"], [matrix])
            self.assertEqual(Index(root, {}).ids, set())
            self.assertEqual(list(root.glob("shard-*")), [])
            index.append(["page"], [matrix])
            self.assertEqual(Index(root, {}).ids, {"page"})

    def test_bad_offset_and_checksum(self):
        matrix = np.ones((3, 4), dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            index = Index(root, {})
            index.append(["first"], [matrix])
            shard = root / "shard-00000000"
            metadata = shard / "shard.json"
            content = json.loads(metadata.read_text(encoding="utf-8"))
            metadata.write_text(
                json.dumps({**content, "ids": ["switched"]}), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "checksum"):
                Index(root, {}).verify()
            metadata.write_text(json.dumps(content), encoding="utf-8")
            with (shard / "vectors.npy").open("r+b") as file:
                file.seek(-1, 2)
                file.write(b"\x00")
            with self.assertRaisesRegex(ValueError, "checksum"):
                Index(root, {}).verify()
            content["offsets"] = [0, 1]
            metadata.write_text(json.dumps(content), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid index vectors"):
                Index(root, {})


if __name__ == "__main__":
    unittest.main()
