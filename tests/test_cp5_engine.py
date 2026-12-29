import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from yearproj.cp5.engine import build, inputs, search
from yearproj.cp5.inputs import digest, encode, fingerprint, write
from yearproj.cp5.multimodal import answer, generate, record_from_hits
from yearproj.cp5.multivector import Index
from yearproj.cp5.protocol import contexts
from yearproj.generation.rag_generation import GeneratorError
from yearproj.pipeline.multimodal import (
    GlobalTextRetriever,
    MultimodalPipeline,
    VisualRetriever,
)
from yearproj.retrieval.rag_retrieval import RetrievalRun
from yearproj.retrieval.retrieval_contract import RankedHit
from yearproj.retrieval.staged_retrieval import Query


class EngineTest(unittest.TestCase):
    def test_global_text_preserves_scope_and_rejects_hints(self):
        engine = Mock(method="bm25")
        retriever = GlobalTextRetriever(engine)
        with self.assertRaises(ValueError):
            retriever.search(Query("q", brand="X"))
        with patch(
            "yearproj.pipeline.multimodal.text_search",
            return_value={
                "hits": [{"doc_id": "MAN-1", "page_num": 1, "score": 0.5}],
                "document_hits": ["MAN-1"],
                "scope": ["MAN-1", "MAN-2"],
            },
        ) as call:
            result = retriever.search(Query("q"))
        call.assert_called_once_with(engine, "q", "end_to_end")
        self.assertEqual(result.hits[0].key, ("MAN-1", 1))
        self.assertEqual(result.effective_scope, frozenset({"MAN-1", "MAN-2"}))

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.pages = {}
        for i in [1, 2]:
            path = self.root / f"{i}.jpg"
            Image.new("RGB", (20, 30), (i * 100,) * 3).save(path)
            self.pages[str(i)] = {
                "doc_id": f"MAN-{i}",
                "page_id": str(i),
                "status": "rendered",
                "page_num": 1,
                "image_path": path.name,
                "image_sha256": digest(path),
                "pdf_sha256": "a" * 64,
            }
        self.query = {
            "id": "q",
            "question": "Which?",
            "allowed_docs": ["MAN-1"],
            "top_k": 10,
        }
        write(self.root / "index.jsonl", self.pages.values())
        write(self.root / "queries.jsonl", [self.query])
        (self.root / "protocol.json").write_text(
            encode(
                {
                    "index_sha256": digest(self.root / "index.jsonl"),
                    "queries_sha256": digest(self.root / "queries.jsonl"),
                    "visual_manifest": "v",
                }
            )
        )
        self.encoder = Mock(model="m", revision="r", parameters={})
        self.encoder.images.side_effect = lambda images: [
            np.array([[img.getpixel((0, 0))[0], 1.0]], np.float32) for img in images
        ]
        self.encoder.queries.return_value = [np.array([[1.0, 0.0]], np.float32)]
        self.cache = self.root / "cache"
        self.identity = {
            "model": "m",
            "revision": "r",
            "parameters": {},
            "visual_manifest": "v",
            "torch": "1",
            "transformers": "1",
            "pillow": "1",
        }
        self.store = Index(self.cache, self.identity)

    def test_resume_restrict_and_hash(self):
        _, pages, queries = inputs(self.root)
        self.assertEqual(
            build(self.store, {"1": pages["1"]}, self.encoder, self.root, 1), 1
        )
        store = Index(self.cache, self.identity)
        self.assertEqual(build(store, pages, self.encoder, self.root, 2), 1)
        self.assertEqual(build(store, pages, self.encoder, self.root, 1), 0)
        self.assertEqual(self.encoder.images.call_count, 2)
        row = search(store, pages, self.encoder, queries["q"], "cpu", 1)
        self.assertEqual([h["doc_id"] for h in row["hits"]], ["MAN-1"])
        (self.root / "queries.jsonl").write_text("{}")
        with self.assertRaises(ValueError):
            inputs(self.root)
        (self.root / "1.jpg").write_bytes(b"corrupt")
        with self.assertRaises(ValueError):
            build(Index(self.root / "other", {}), pages, self.encoder, self.root, 1)

    @patch("yearproj.pipeline.multimodal.version", return_value="1")
    def test_live_hybrid_and_incomplete_snapshot(self, _version):
        (self.cache / "catalog.json").write_text(
            encode({k: fingerprint(p) for k, p in self.pages.items()})
        )
        with self.assertRaises(ValueError):
            VisualRetriever(self.root, self.cache, self.encoder, "cpu")
        build(self.store, self.pages, self.encoder, self.root, 2)
        text = Mock()
        text.search.return_value = RetrievalRun(
            (RankedHit("MAN-1", 1, 1.0),),
            ("MAN-1",),
            frozenset(["MAN-1"]),
            "",
            "unknown",
        )
        hybrid = VisualRetriever(self.root, self.cache, self.encoder, "cpu", text)
        self.assertEqual(
            [h.key for h in hybrid.search(Query("q")).hits], [("MAN-1", 1)]
        )
        text.search.return_value = RetrievalRun(
            (), (), frozenset(), "Which model?", "unknown"
        )
        self.assertEqual(
            MultimodalPipeline(hybrid, Mock()).answer(Query("q"))["status"],
            "needs_clarification",
        )

    def test_mixed_visual_only_and_validation(self):
        pages = {(p["doc_id"], 1): p for p in self.pages.values()}
        hits = [{"doc_id": "MAN-1", "page_num": 1, "regions": [[0, 0, 0.7, 0.5]]}]
        record = record_from_hits("q", hits, pages, {}, "mixed", "q")
        with (
            patch("yearproj.cp5.protocol.visual_pages", return_value=pages),
            patch("yearproj.cp5.protocol.VISUAL", self.root),
            patch("yearproj.cp5.protocol.read", return_value=[]),
        ):
            exported = next(
                contexts(
                    {"system": {"configuration": "E"}},
                    [{"id": "q", "question": "q"}],
                    [{"hits": hits}],
                    "E",
                    include_regions=True,
                )
            )
        self.assertEqual(record, exported)
        g = Mock(last_usage={})
        g.generate.return_value = {
            "claims": [{"text": "Button", "citations": [{"id": "E2", "quote": ""}]}],
            "status": "answered",
            "reason": "",
            "clarification": "",
        }
        trace = answer(record, pages, g, root=self.root)
        self.assertEqual(trace["status"], "answered", trace["validation"])
        self.assertEqual(trace["citations"][0]["bbox"], [0, 0, 0.7, 0.5])
        self.assertNotIn("base64", encode(trace))
        self.assertFalse(trace["validation"]["semantic_verified"])
        g.generate.return_value["claims"][0]["citations"][0]["id"] = "E3"
        self.assertEqual(
            answer(record, pages, g, root=self.root)["status"], "invalid_response"
        )

    def test_timeout_not_refusal(self):
        pages = {("MAN-1", 1): self.pages["1"]}
        record = record_from_hits(
            "q",
            [{"doc_id": "MAN-1", "page_num": 1}],
            pages,
            {("MAN-1", 1): "info"},
            "text",
        )
        g = Mock()
        g.generate.side_effect = GeneratorError("timeout", kind="timeout")
        out = io.StringIO()
        result = generate([record], pages, g, {}, out)
        self.assertEqual(result[0]["status"], "timeout")
        self.assertIn("error", json.loads(out.getvalue()))
