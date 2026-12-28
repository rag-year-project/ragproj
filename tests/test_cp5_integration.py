"""Synthetic integration fixtures and a separate public archive regression."""

import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from yearproj.cp5 import protocol
from yearproj.cp5.adapters import replay, search
from yearproj.cp5.inputs import bank
from yearproj.cp5.judge import AXES, calibrate, prepare


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {
                "id": "q",
                "doc_id": "m",
                "question": "Where?",
                "reference_answer": "hidden",
                "required_facts": ["x"],
                "modality": "image",
                "evidence_sets": [
                    [{"doc_id": "m", "page_num": 1, "bbox": [0, 0, 1, 1]}]
                ],
            }
        ]
        self.preds = [
            {"id": "q", "scope": ["m"], "hits": [{"doc_id": "m", "page_num": 1}]}
        ]

    def test_blind_query_and_scopes(self):
        request = protocol.requests(self.rows, self.preds, "end_to_end")[0]
        self.assertEqual(
            request,
            {"id": "q", "question": "Where?", "allowed_docs": None, "top_k": 10},
        )
        with self.assertRaises(ValueError):
            search(None, "Where?", "routed", "m")
        for mode in ("routed", "end_to_end", "oracle"):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                protocol.check(
                    self.rows,
                    [{**self.preds[0], "scope": ["b"], "document_hits": ["b"]}],
                    mode,
                    {("m", 1), ("b", 1)},
                )
        for hits in (self.preds[0]["hits"] * 2, [{"doc_id": "m", "page_num": 2}]):
            with self.assertRaises(ValueError):
                protocol.check(
                    self.rows, [{**self.preds[0], "hits": hits}], "oracle", {("m", 1)}
                )
        with self.assertRaises(ValueError):
            protocol.align(self.rows, self.preds * 2)

    def test_import_compare_and_tamper(self):
        with (
            TemporaryDirectory() as temp,
            patch.object(protocol, "bank", return_value=self.rows),
            patch.object(protocol, "universe", return_value={("m", 1)}),
            patch.object(
                protocol,
                "visual_pages",
                return_value={
                    ("m", 1): {"image_path": "p.png", "image_sha256": "test"}
                },
            ),
            patch.object(protocol, "digest", return_value="test"),
        ):
            root = Path(temp)
            a, d, g = root / "a", root / "d", root / "g"
            protocol.save(
                a,
                "visual",
                self.rows,
                self.preds,
                "oracle",
                {"method": "bm25", "configuration": "A"},
            )
            config = {
                "model": "fixture",
                "revision": "test",
                "seed": 42,
                "parameters": {},
                "configuration": "D",
                "mode": "oracle",
                "pool": "common",
                "visual_manifest": "test",
                "queries_sha256": protocol.request_hash(
                    self.rows, self.preds, "oracle"
                ),
                "index_sha256": sha256(
                    b'{"image_path": "p.png", "image_sha256": "test"}\n'
                ).hexdigest(),
            }
            protocol.attach(
                a,
                d,
                config,
                [
                    {
                        "id": "q",
                        "hits": [
                            {"doc_id": "m", "page_num": 1, "regions": [[0, 0, 1, 1]]}
                        ],
                    }
                ],
                False,
            )
            metrics = protocol.paired(a, d)["comparison"]["overall"]["metrics"]
            self.assertEqual(metrics["cer@10"]["delta"], 0)
            self.assertEqual(metrics["grounded_cer@10"]["n_pairs"], 0)
            config.update(
                prompt_sha256="b" * 64,
                parameters={"temperature": 0, "max_tokens": 20, "context_tokens": 120},
            )
            protocol.export(d, root / "context.jsonl", "D")
            data = (root / "context.jsonl").read_bytes()
            self.assertNotIn(b"hidden", data)
            self.assertNotIn(b"regions", data)
            with self.assertRaisesRegex(ValueError, "Контекст"):
                protocol.attach(d, g, config, [{"id": "q", "answer": "x"}], True)
            config["contexts_sha256"] = sha256(data).hexdigest()
            assessment = {
                "source": "human",
                "reviewer": "fixture",
                "component_ratings": [2],
            }
            protocol.attach(
                d,
                g,
                config,
                [{"id": "q", "answer": "x", "assessment": assessment}],
                True,
            )
            summary = json.loads((g / "summary.json").read_bytes())
            self.assertEqual(summary["overall"]["metrics"]["grounded_cer@10"]["sum"], 1)
            with self.assertRaises(ValueError):
                protocol.paired(d, g)
            (g / "predictions.jsonl").write_text('{"id":"q","hits":[]}\n')
            with self.assertRaises(ValueError):
                protocol.load(g)

    def test_grounding_misses_cannot_disappear(self):
        rows = [*self.rows, {**self.rows[0], "id": "other"}]
        first = {**self.preds[0], "grounding_evaluated": True}
        miss = {"id": "other", "scope": ["m"], "hits": []}
        with self.assertRaisesRegex(ValueError, "grounding_evaluated"):
            protocol.check(rows, [first, miss], "oracle", {("m", 1)})
        miss["grounding_evaluated"] = True
        protocol.check(rows, [first, miss], "oracle", {("m", 1)})

    def test_open_archive(self):
        rows = bank("validation")
        for method, total in [("bm25", 11), ("tfidf", 10), ("e5", 11)]:
            preds = replay(rows, method)
            self.assertEqual(len(preds), 46)
            self.assertEqual(
                sum(
                    protocol.score(r, p, 10)["cer"]
                    for r, p in zip(rows, preds, strict=True)
                ),
                total,
            )

    def test_judge_calibration(self):
        cases = [
            {**self.rows[0], "id": k, "doc_id": k, "answer": "x", "contexts": ["x"]}
            for k in ("a", "b")
        ]
        batch = prepare(
            cases, {"model": "test", "revision": "0", "parameters": {}, "seed": 42}
        )
        model = [
            {
                "id": x["id"],
                "case_sha256": x["case_sha256"],
                "ratings": dict.fromkeys(AXES, 2),
                "rationale": "test",
            }
            for x in batch
        ]
        experts = [
            {
                **x,
                "ratings": dict.fromkeys(AXES, 1),
                "source": "human",
                "reviewer": "fixture",
                "split": s,
            }
            for x, s in zip(model, ("calibration", "audit"), strict=True)
        ]
        result = calibrate(batch, model, experts)["axes"]["correctness"]["audit"]["all"]
        self.assertEqual(result["raw"]["bias"], 1)
        self.assertEqual(result["calibrated"]["bias"], 0)
        batch[1]["doc_id"] = "a"
        with self.assertRaises(ValueError):
            calibrate(batch, model, experts)
