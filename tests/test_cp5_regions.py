import unittest

from yearproj.cp5.regions import aggregate_regions, retrieve, select_regions


def _page(doc, number):
    return {
        "doc_id": doc,
        "page_num": number,
        "page_id": f"{doc}/{number}",
        "pdf_sha256": "a" * 64,
    }


def _region(page, identifier, kind, bbox):
    return dict(
        page, region_id=identifier, kind=kind, bbox_norm=bbox, crop_path="exists.png"
    )


class RegionPilotTests(unittest.TestCase):
    def test_selects_types_with_deduplication(self):
        page = _page("MAN-1", 1)
        regions = [
            _region(page, "image", "embedded_image", [0.1, 0.1, 0.4, 0.4]),
            _region(page, "t2", "table", [0.7, 0.7, 0.9, 0.9]),
            _region(page, "t1", "table", [0.1, 0.1, 0.4, 0.4]),
            _region(page, "p1", "plot", [0.5, 0.5, 0.6, 0.6]),
            _region(page, "text", "text_block", [0, 0, 1, 1]),
        ]
        self.assertEqual(
            [r["region_id"] for r in select_regions(reversed(regions), 3)],
            ["t1", "p1", "t2"],
        )

    def test_aggregate_retains_best_crop_and_origin(self):
        page = _page("MAN-1", 2)
        other = _page("MAN-2", 4)
        first = _region(page, "r1", "table", [0.1, 0.1, 0.4, 0.4])
        crops = {
            "r1": first,
            "r2": _region(page, "r2", "embedded_image", [0.4, 0.4, 0.8, 0.8]),
            "r3": _region(other, "r3", "table", [0.1, 0.1, 0.4, 0.4]),
        }
        hits = aggregate_regions([("r1", 8.0), ("r2", 5.0), ("r3", 4.0)], crops)
        self.assertEqual(
            [r["page_id"] for r in hits], [page["page_id"], other["page_id"]]
        )
        self.assertEqual(hits[0]["region_ids"], ["r1"])
        self.assertEqual(hits[0]["regions"], [first["bbox_norm"]])
        self.assertEqual(hits[0]["pdf_sha256"], page["pdf_sha256"])

    def test_rerank_keeps_scope_and_retains_pages_without_crops(self):
        first, second, excluded = [_page("MAN-1", i) for i in range(1, 4)]
        pages = {p["page_id"]: p for p in (first, second, excluded)}
        crops = {
            "r1": _region(first, "r1", "table", [0.1, 0.1, 0.4, 0.4]),
            "r3": _region(excluded, "r3", "table", [0.4, 0.4, 0.8, 0.8]),
        }
        scopes = []

        def find_regions(k, allowed):
            scopes.append(allowed)
            return [(key, 1.0) for key in ("r3", "r1") if key in allowed][:k]

        def find_pages(k, allowed):
            return [
                (p["page_id"], value)
                for p, value in ((first, 2.0), (second, 1.0))
                if p["page_id"] in allowed
            ][:k]

        runs = retrieve(
            {"id": "q", "top_k": 2, "allowed_docs": ["MAN-1"]},
            pages,
            crops,
            find_pages,
            find_regions,
        )
        self.assertEqual(scopes, [{"r1", "r3"}, {"r1"}])
        self.assertEqual([r["page_num"] for r in runs["region"]["hits"]], [3, 1])
        self.assertEqual([r["page_num"] for r in runs["rerank"]["hits"]], [1, 2])
        self.assertNotIn("grounding_evaluated", runs["page"])
        self.assertTrue(runs["rerank"]["grounding_evaluated"])


if __name__ == "__main__":
    unittest.main()
