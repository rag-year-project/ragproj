"""Проверка загрузки и автономной работы с подготовленным корпусом."""

import hashlib
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

from yearproj import config


class TestAssets(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.archive = root / "example.zip"
        self.data = root / "data"
        with ZipFile(self.archive, "w") as archive:
            archive.writestr("v2/page", b"page")
        self.manifest = {
            "archive": self.archive.name,
            "sha256": hashlib.sha256(self.archive.read_bytes()).hexdigest(),
            "files": {"v2/page": hashlib.sha256(b"page").hexdigest()},
        }
        mock = patch.object(config, "ASSETS", self.manifest)
        mock.start()
        self.addCleanup(mock.stop)

    def test_download_once_and_detect_local_change(self):
        with patch.object(
            config, "urlopen", return_value=self.archive.open("rb")
        ) as get:
            config.prepare(self.data)
            config.prepare(self.data)
            path = self.data / "v2/page"
            self.assertEqual(path.read_bytes(), b"page")
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                config.prepare(self.data)
            self.assertEqual(path.read_bytes(), b"changed")
            get.assert_called_once()

    def test_bad_archive_is_not_installed(self):
        self.archive.write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            config.prepare(self.data, self.archive)
        self.assertFalse(self.data.exists())

    def test_bad_member_is_not_installed(self):
        self.manifest["files"]["v2/page"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            config.prepare(self.data, self.archive)
        self.assertFalse(self.data.exists())

    def test_unexpected_member_is_not_installed(self):
        self.manifest["files"].clear()
        with self.assertRaisesRegex(ValueError, "манифеста"):
            config.prepare(self.data, self.archive)
        self.assertFalse(self.data.exists())


@unittest.skipUnless(
    os.getenv("YEARPROJ_TEST_CORPUS") == "1", "Требуется подготовленный корпус"
)
class TestRuntimeCorpus(unittest.TestCase):
    def test_manual_page(self):
        from yearproj.context.context_builder import ContextBuilder
        from yearproj.retrieval.rag_retrieval import RetrievalBackend
        from yearproj.retrieval.staged_retrieval import Query

        data = config.CORPUS_DIR
        chunks = data / "chunks.jsonl"
        backend = RetrievalBackend.load("bm25", data, chunks=chunks)
        query = Query(
            "Как заранее отключить автоматический подогрев у мультиварки REDMOND RMC-M90?",
            "REDMOND",
            "мультиварка",
            "RMC-M90",
        )
        self.assertEqual(backend.search(query).hits[0].key, ("MAN-23", 12))
        context = ContextBuilder.from_export(chunks, data=data)
        self.assertEqual(len(context.chunks), 10077)
