import unittest
from pathlib import Path
from unittest.mock import patch

from yearproj.cp5.fusion import attach_fusion, fuse


def hit(page, score=None, doc="MAN-1"):
    value = {"doc_id": doc, "page_num": page}
    if score is not None:
        value["score"] = score
    return value


class FusionTests(unittest.TestCase):
    def test_rrf_agreement_and_repeatable_ties(self):
        merged = fuse([hit(4), hit(1)], [hit(3), hit(1)])
        self.assertEqual([x["page_num"] for x in merged], [1, 3, 4])
        self.assertAlmostEqual(merged[0]["score"], 1 / 62)
        self.assertEqual(fuse([hit(3), hit(1)], [hit(4), hit(1)]), merged)

    def test_weight_and_depth(self):
        left, right = [hit(4), hit(1)], [hit(3), hit(1)]
        self.assertEqual(
            [h["page_num"] for h in fuse(left, right, weight=0.25, depth=1)], [4, 3]
        )
        self.assertEqual(
            [h["page_num"] for h in fuse(left, right, weight=0.75, depth=1)], [3, 4]
        )
        self.assertEqual(fuse([], []), [])
        self.assertEqual([h["page_num"] for h in fuse(left, right, weight=1)], [3, 1])

    def test_min_max_and_flat_scores(self):
        left = [hit(1, -8), hit(3, -9), hit(2, -10)]
        right = [hit(3, 100), hit(4, 0), hit(2, -100)]
        merged = fuse(left, right, method="normalized")
        self.assertEqual([x["page_num"] for x in merged], [3, 1, 4, 2])
        self.assertEqual([x["score"] for x in merged], [0.75, 0.5, 0.25, 0])
        flat = fuse([hit(2, 0), hit(1, 0)], [], method="normalized")
        self.assertEqual([x["page_num"] for x in flat], [2, 1])
        wide = fuse([hit(2, 1e308), hit(1, -1e308)], [], method="normalized")
        self.assertEqual([x["score"] for x in wide], [0.5, 0.0])

    def test_invalid_fusion(self):
        for kwargs in ({"weight": float("nan")}, {"depth": 0}, {"method": "bad"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                fuse([hit(1)], [], **kwargs)
        with self.assertRaisesRegex(ValueError, "Repeated"):
            fuse([hit(1), hit(1)], [])
        for bad in (None, float("inf"), True):
            with (
                self.subTest(bad=bad),
                self.assertRaisesRegex(ValueError, "finite score"),
            ):
                fuse([hit(1, bad)], [], method="normalized")
        self.assertEqual(fuse([hit(1)], [], method="normalized", weight=1), [])

    def test_attach_e_preserves_visual_grounding_and_run_provenance(self):
        base, text, visual, output = map(Path, ("base", "text", "visual", "output"))
        controls = {"mode": "oracle", "pool": "common", "seed": 42, "top_k": 10}
        common = {"bank": "visual", "controls": controls}
        visual_config = {
            "model": "vidore/colpali",
            "revision": "pinned",
            "mode": "oracle",
            "pool": "common",
            "queries_sha256": "queries",
            "index_sha256": "index",
            "visual_manifest": "manifest",
        }
        bbox = [0.1, 0.2, 0.8, 0.9]
        row = {"id": "Q1", "scope": ["MAN-1"]}
        loaded = [
            ({**common, "system": {"method": "bm25"}}, [], [row]),
            (
                {**common, "system": {"method": "e5"}, "predictions": "left-sha"},
                [],
                [{**row, "hits": [hit(2), hit(1)]}],
            ),
            (
                {
                    **common,
                    "system": {
                        "configuration": "D",
                        "retriever": visual_config,
                        "method": "visual",
                    },
                    "predictions": "right-sha",
                },
                [],
                [{**row, "hits": [{**hit(1), "regions": [bbox]}]}],
            ),
        ]
        with (
            patch("yearproj.cp5.fusion.protocol.load", side_effect=loaded),
            patch("yearproj.cp5.fusion.protocol.attach") as attach,
        ):
            attach_fusion(base, text, visual, output)
            source, destination, config, records = attach.call_args.args
            self.assertEqual((source, destination), (base, output))
            self.assertFalse(attach.call_args.kwargs["generation"])
            self.assertEqual(config["configuration"], "E")
            self.assertEqual(config["parameters"]["text_predictions"], "left-sha")
            self.assertEqual(config["parameters"]["visual_predictions"], "right-sha")
            self.assertEqual(records[0]["hits"][0]["regions"], [bbox])
            self.assertTrue(records[0]["grounding_evaluated"])

        loaded[2][2][0]["scope"] = ["MAN-2"]
        with (
            patch("yearproj.cp5.fusion.protocol.load", side_effect=loaded),
            self.assertRaisesRegex(ValueError, "scopes"),
        ):
            attach_fusion(base, text, visual, output)


if __name__ == "__main__":
    unittest.main()
