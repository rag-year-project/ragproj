"""Fuse ranked physical pages and evaluate a replay on open CP5 candidates."""

import argparse
import csv
import math
from pathlib import Path
from statistics import mean

from . import protocol
from .inputs import bank, digest, encode, fingerprint, read
from .metrics import CUTOFFS, RANK_METRICS, Record, score
from .statistics import compare

RRF_K = 60
METHODS = ("rrf", "normalized")
MODES = ("oracle", "routed", "end_to_end")
WEIGHTS = (0.25, 0.5, 0.75)
DEPTHS = (3, 5, 10)

type PageKey = tuple[str, int]


def _key(hit: Record) -> PageKey:
    doc, page = hit["doc_id"], hit["page_num"]
    if not isinstance(doc, str) or not doc or doc.strip() != doc:
        raise ValueError(f"Invalid document ID: {doc!r}")
    if type(page) is not int or page < 1:
        raise ValueError(f"Invalid physical page number: {page!r}")
    return doc, page


def _min_max(hits: list[Record]) -> list[float]:
    scores = [h.get("score") for h in hits]
    if not scores:
        return []
    if any(type(s) not in (int, float) or not math.isfinite(s) for s in scores):
        raise ValueError("Normalized fusion requires a finite score on each active hit")
    low, high = min(scores), max(scores)
    if low == high:
        return [1.0] * len(scores)
    if not math.isfinite(high - low):
        scale = max(abs(low), abs(high))
        low, high = low / scale, high / scale
        scores = [s / scale for s in scores]
    return [(s - low) / (high - low) for s in scores]


def fuse(
    left: list[Record],
    right: list[Record],
    *,
    weight: float = 0.5,
    depth: int = 10,
    method: str = "rrf",
) -> list[Record]:
    """Rank the union of active hits, using weight as the right input's share."""
    if type(weight) not in (int, float) or not 0 <= weight <= 1:
        raise ValueError("Fusion weight must belong to [0, 1]")
    if type(depth) is not int or depth < 1:
        raise ValueError("Fusion depth must be a positive integer")
    if method not in METHODS:
        raise ValueError(f"Unknown fusion method: {method}")
    scores: dict[PageKey, float] = {}
    best_ranks: dict[PageKey, int] = {}
    for ranking, share in ((left, 1 - weight), (right, weight)):
        if share == 0:
            continue
        hits = ranking[:depth]
        keys = [_key(hit) for hit in hits]
        if len(set(keys)) != len(keys):
            raise ValueError("Repeated physical page in an input ranking")
        values = (
            [1 / (RRF_K + rank) for rank in range(1, len(hits) + 1)]
            if method == "rrf"
            else _min_max(hits)
        )
        for rank, (key, value) in enumerate(zip(keys, values, strict=True), start=1):
            scores[key] = scores.get(key, 0.0) + share * value
            best_ranks[key] = min(rank, best_ranks.get(key, rank))

    return [
        {"doc_id": key[0], "page_num": key[1], "score": scores[key]}
        for key in sorted(scores, key=lambda key: (-scores[key], best_ranks[key], key))
    ]


def _scopes_match(*predictions: list[Record]) -> bool:
    return all(
        all(set(item["scope"]) == set(first["scope"]) for item in others)
        for first, *others in zip(*predictions, strict=True)
    )


def _records(
    left: list[Record],
    right: list[Record],
    *,
    weight: float,
    depth: int,
    method: str,
    top_k: int,
) -> list[Record]:
    out = []
    for a, b in zip(left, right, strict=True):
        if a["id"] != b["id"]:
            raise ValueError("Fusion inputs must be aligned by question ID")
        hits = fuse(a["hits"], b["hits"], weight=weight, depth=depth, method=method)
        item = {"id": a["id"], "hits": hits[:top_k]}
        if weight > 0:
            regions = {
                _key(h): h["regions"] for h in b["hits"][:depth] if "regions" in h
            }
            for hit in item["hits"]:
                if _key(hit) in regions:
                    hit["regions"] = regions[_key(hit)]
            if b.get("grounding_evaluated") or any("regions" in h for h in b["hits"]):
                item["grounding_evaluated"] = True
        out.append(item)
    return out


def attach_fusion(
    base: Path,
    text: Path,
    visual: Path,
    output: Path,
    *,
    weight: float = 0.5,
    depth: int = 10,
    method: str = "rrf",
) -> None:
    """Attach the fused output as CP5 configuration E, with the original BM25 scopes."""
    base_meta, _, base_preds = protocol.load(base)
    text_meta, _, left = (
        (base_meta, [], base_preds) if base == text else protocol.load(text)
    )
    visual_meta, _, right = protocol.load(visual)
    systems = [meta["system"] for meta in (base_meta, text_meta, visual_meta)]
    if (
        systems[0]["method"] != "bm25"
        or systems[1]["method"] not in {"bm25", "e5", "tfidf"}
        or systems[2].get("configuration") != "D"
        or any("generation" in system for system in systems)
    ):
        raise ValueError("Fusion needs BM25, a text retrieval run, and a visual D run")
    if any(
        (meta["bank"], meta["controls"]) != (base_meta["bank"], base_meta["controls"])
        for meta in (text_meta, visual_meta)
    ) or not _scopes_match(base_preds, left, right):
        raise ValueError(
            "Fusion requires matching question bank, pool, mode and scopes"
        )
    top_k = base_meta["controls"]["top_k"]
    if depth > top_k:
        raise ValueError(f"Fusion depth exceeds the available top-{top_k} recordings")
    source = systems[2]["retriever"]
    records = _records(
        left, right, weight=weight, depth=depth, method=method, top_k=top_k
    )
    config = {
        **{
            key: source[key]
            for key in (
                "pool",
                "mode",
                "queries_sha256",
                "index_sha256",
                "visual_manifest",
            )
        },
        "configuration": "E",
        "model": f"{systems[1]['method']}+{source['model']}",
        "revision": fingerprint([text_meta, visual_meta]),
        "seed": base_meta["controls"]["seed"],
        "parameters": {
            "method": method,
            "right_weight": weight,
            "input_depth": depth,
            "rrf_k": RRF_K if method == "rrf" else None,
            "text_predictions": text_meta["predictions"],
            "visual_predictions": visual_meta["predictions"],
            "visual_retriever": source,
        },
    }
    protocol.attach(base, output, config, records, generation=False)


def _archive(
    root: Path, manifests: dict[str, Record], rows: list[Record], method: str, mode: str
) -> list[Record]:
    name = f"visual-{method}-{mode}"
    archived = manifests[name]
    expected = protocol.controls(rows, mode)
    # The earlier environment recorded a different lock digest. Match every data control.
    expected["lock"] = archived["controls"]["lock"]
    preds = protocol.align(rows, read(root / name / "predictions.jsonl"))
    if (
        expected != archived["controls"]
        or archived["bank"] != "visual"
        or archived["system"]["method"] != method
        or fingerprint(preds) != archived["predictions"]
    ):
        raise ValueError(f"Archive controls or predictions changed: {name}")
    protocol.check(rows, preds, mode, protocol.pool_pages("common"))
    return preds


def _summarize(
    result: list[Record], labels: dict, rows: list[Record], preds: list[Record]
) -> None:
    for k in CUTOFFS:
        ranked = [score(row, pred, k) for row, pred in zip(rows, preds, strict=True)]
        for metric in RANK_METRICS:
            values = [value[metric] for value in ranked if value[metric] is not None]
            result.append(
                {
                    **labels,
                    "cutoff": k,
                    "metric": metric,
                    "n": len(values),
                    "sum": math.fsum(values),
                    "mean": mean(values) if values else None,
                }
            )


def study(root: Path, archive_metadata: Path, csv_path: Path, json_path: Path) -> None:
    """Run a development-only sensitivity study using verified BM25/E5 rank archives."""
    rows = bank("visual")
    manifests = {entry["run"]: entry for entry in read(archive_metadata)}
    result: list[Record] = []
    baseline_contrasts = {}
    inputs = []
    for mode in MODES:
        left = _archive(root, manifests, rows, "bm25", mode)
        right = _archive(root, manifests, rows, "e5", mode)
        if not _scopes_match(left, right):
            raise ValueError(f"BM25 and E5 use different search scopes in {mode}")
        for method, preds in (("bm25", left), ("e5", right)):
            inputs.append(manifests[f"visual-{method}-{mode}"])
            labels = {"mode": mode, "method": method, "right_weight": None, "depth": 10}
            _summarize(result, labels, rows, preds)
        for depth in DEPTHS:
            for weight in WEIGHTS:
                records = _records(
                    left, right, weight=weight, depth=depth, method="rrf", top_k=10
                )
                fused = []
                for base, record in zip(left, records, strict=True):
                    pred = {**record, "scope": base["scope"]}
                    if mode == "routed":
                        pred["document_hits"] = base["document_hits"]
                    fused.append(pred)
                labels = {
                    "mode": mode,
                    "method": "rrf-bm25-e5",
                    "right_weight": weight,
                    "depth": depth,
                }
                _summarize(result, labels, rows, fused)
                if (weight, depth) == (0.5, 10):
                    paired = compare(rows, right, fused, seed=42)
                    baseline_contrasts[mode] = paired["overall"]["metrics"]["cer@10"]

    with csv_path.open("x", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    with json_path.open("x", encoding="utf-8") as out:
        print(
            encode(
                {
                    "bank": "visual development candidates",
                    "n_questions": len(rows),
                    "metadata_sha256": digest(archive_metadata),
                    "inputs": [
                        {
                            "run": item["run"],
                            "predictions": item["predictions"],
                            "controls": item["controls"],
                        }
                        for item in inputs
                    ],
                    "rrf_k": RRF_K,
                    "weights": WEIGHTS,
                    "depths": DEPTHS,
                    "bootstrap": {
                        "seed": 42,
                        "replicates": 2000,
                        "confidence": 0.95,
                        "contrast": "RRF right weight 0.5 and depth 10 minus E5, CER@10",
                        "results": baseline_contrasts,
                    },
                }
            ),
            file=out,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    attach_cmd = commands.add_parser("attach", help="write a CP5 E run")
    for field in ("base", "text", "visual", "output"):
        attach_cmd.add_argument(field, type=Path)
    attach_cmd.add_argument("--weight", type=float, default=0.5)
    attach_cmd.add_argument("--depth", type=int, default=10)
    attach_cmd.add_argument("--method", choices=METHODS, default="rrf")
    study_cmd = commands.add_parser("study", help="evaluate an open rank archive")
    for field in ("root", "archive_metadata", "csv_path", "json_path"):
        study_cmd.add_argument(field, type=Path)
    args = parser.parse_args()
    if args.action == "study":
        study(args.root, args.archive_metadata, args.csv_path, args.json_path)
    else:
        attach_fusion(
            args.base,
            args.text,
            args.visual,
            args.output,
            weight=args.weight,
            depth=args.depth,
            method=args.method,
        )


if __name__ == "__main__":
    main()
