"""Evaluate short diagnostic runs without marking their subset as the common pool."""

import argparse
import json
from pathlib import Path
from statistics import mean

from .engine import inputs
from .fusion import fuse
from .inputs import PAGES, ROOT, bank, encode, index, read, write
from .metrics import score_at_cutoffs
from .multimodal import record_from_hits
from .protocol import load, visual_pages


def prepare(root: Path, output: Path):
    spec = json.loads((ROOT / "reports/cp5/final/pilot.json").read_bytes())
    ids = spec["query_ids"]
    protocol, pages, questions = inputs(root / "end_to_end-common")
    scope = {(pages[k]["doc_id"], pages[k]["page_num"]) for k in spec["page_ids"]}
    images = visual_pages()
    texts = {(p["doc_id"], p["page_num"]): p["text"] for p in read(PAGES)}
    results = {}
    for method in ("bm25", "e5", "tfidf"):
        _, _, preds = load(root / f"visual-{method}-end_to_end")
        results[method] = {
            r["id"]: [h for h in r["hits"] if (h["doc_id"], h["page_num"]) in scope]
            for r in preds
            if r["id"] in ids
        }
    for model in ("colpali", "colqwen"):
        for suffix in ("", "-plus"):
            folder = root / (model + suffix)
            meta = json.loads((folder / "config.json").read_bytes())
            expected = (
                spec
                if not suffix
                else json.loads(
                    (ROOT / "reports/cp5/final/pilot-plus.json").read_bytes()
                )
            )
            if (
                meta["configuration"] != "pilot"
                or meta["pilot"] != expected
                or meta["queries_sha256"] != protocol["queries_sha256"]
            ):
                raise ValueError(f"Different pilot: {folder}")
            preds = index(read(folder / "hits.jsonl"))
            if set(preds) != set(ids):
                raise ValueError("Incomplete pilot")
            results[model + suffix] = {k: preds[k]["hits"] for k in ids}
    for left in ("bm25", "e5"):
        for right in ("colpali", "colqwen"):
            for weight in (0.25, 0.5, 0.75):
                for depth in (1, 3, 6):
                    name = f"{left}+{right}:{weight}:{depth}"
                    results[name] = {
                        key: fuse(
                            results[left][key],
                            results[right][key],
                            weight=weight,
                            depth=depth,
                        )[:10]
                        for key in ids
                    }
    output.mkdir(parents=True, exist_ok=False)
    for name, method in [
        ("D1", "colpali"),
        ("D2", "colqwen"),
        ("E", "e5+colqwen:0.5:6"),
    ]:
        kind = "mixed" if name == "E" else "image"
        write(
            output / f"{name}.jsonl",
            [
                record_from_hits(
                    questions[key]["question"],
                    results[method][key],
                    images,
                    texts,
                    kind,
                    key,
                )
                for key in ids
            ],
        )
    # Reference labels only enter scoring after the blind contexts have been written.
    rows = index(bank("visual"))
    summary = {}
    for name, rankings in results.items():
        scores = [
            score_at_cutoffs(rows[key], {"id": key, "hits": rankings[key]})
            for key in ids
        ]
        summary[name] = {
            "n": len(ids),
            "first": [
                [h[0]["doc_id"], h[0]["page_num"]] if h else None
                for h in (rankings[k] for k in ids)
            ],
            **{
                metric: mean(s[metric] for s in scores)
                for metric in (
                    "cer@1",
                    "cer@5",
                    "cer@10",
                    "recall@1",
                    "recall@5",
                    "recall@10",
                    "mrr@10",
                    "ndcg@10",
                )
            },
        }
    (output / "scores.json").write_text(
        encode({"question_ids": ids, "scores": summary}) + "\n", encoding="utf-8"
    )
    # All six documents were scored, so filtering these rankings is exact.
    # Do not filter the top-10 of the 57-page extension after truncation.
    controls = []
    for mode in ("oracle", "routed", "end_to_end"):
        _, _, requests = inputs(root / f"{mode}-common")
        for model in ("colpali", "colqwen"):
            for key in ids:
                docs = requests[key]["allowed_docs"]
                ranked = results[model][key]
                if {(h["doc_id"], h["page_num"]) for h in ranked} != scope:
                    raise ValueError("Need every pilot score before masking")
                hits = [h for h in ranked if docs is None or h["doc_id"] in docs]
                values = score_at_cutoffs(rows[key], {"id": key, "hits": hits})
                controls.append(
                    {
                        "mode": mode,
                        "model": model,
                        "id": key,
                        "allowed_docs": docs,
                        "hits": hits,
                        "scores": {k: v for k, v in values.items() if v is not None},
                    }
                )
    write(output / "scope_controls.jsonl", controls)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.root, args.output)
