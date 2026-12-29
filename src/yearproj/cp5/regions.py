"""Bounded CP5 region pilot using audited proposals and blind queries."""

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from importlib.metadata import version
from itertools import groupby
from pathlib import Path
from time import perf_counter

from rank_bm25 import BM25Okapi

from yearproj.retrieval.lexical_retrieval import tokenize

from .engine import build
from .fusion import fuse
from .inputs import ROOT, bank, digest, encode, index, read, write
from .metrics import Record, box_iou
from .multivector import Index
from .protocol import VISUAL
from .reporting import report
from .statistics import compare

DOCS = ("MAN-1", "MAN-54", "MAN-70")
KINDS = ("table", "diagram", "plot", "embedded_image", "vector_graphic")
RERANK_DEPTH = 20
RERANK_REGION_WEIGHT = 0.25
MAX_PAGES = 200
MAX_REGIONS_PER_PAGE = 8
METHODS = ("page", "region", "rerank")
type PageKey = tuple[str, int]
type Search = Callable[[int, set[str]], list[tuple[str, float]]]


def _key(row: Record) -> PageKey:
    return row["doc_id"], row["page_num"]


def _rows(path: Path) -> Iterator[Record]:
    with path.open(encoding="utf-8") as file:
        yield from map(json.loads, file)


def _json(path: Path, payload: object) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as file:
        print(encode(payload), file=file)


def _release(root: Path) -> tuple[Record, str]:
    manifest_path = root / "visual_manifest.json"
    manifest_hash = digest(manifest_path)
    audit = json.loads((root / "visual_corpus_audit.json").read_bytes())
    manifest = json.loads(manifest_path.read_bytes())
    if not audit["complete"] or audit["manifest_sha256"] != manifest_hash:
        raise ValueError("the region pilot requires an audited visual release")
    for file in ("visual_pages.jsonl", "visual_regions.jsonl"):
        if digest(root / file) != manifest["files"][file]:
            raise ValueError(f"visual release checksum mismatch for {file}")
    return manifest, manifest_hash


def _area(region: Record) -> float:
    x0, y0, x1, y1 = region["bbox_norm"]
    return (x1 - x0) * (y1 - y0)


def visual_crops(regions: Iterable[Record]) -> Iterator[Record]:
    return (r for r in regions if r["kind"] in KINDS and "crop_path" in r)


def select_regions(regions: Iterable[Record], limit: int) -> list[Record]:
    """Cycle visual types, selecting the largest candidate of each type first."""
    if type(limit) is not int or not 1 <= limit <= MAX_REGIONS_PER_PAGE:
        raise ValueError(f"per-page limit must be between 1 and {MAX_REGIONS_PER_PAGE}")
    groups: dict[str, list[Record]] = defaultdict(list)
    for region in visual_crops(regions):
        groups[region["kind"]].append(region)
    for group in groups.values():
        group.sort(key=lambda r: (-_area(r), r["region_id"]))
    ordered = (
        groups[kind][i] for i in range(limit) for kind in KINDS if i < len(groups[kind])
    )
    selected = []
    for region in ordered:
        # Distinct detector proposals may describe the same visible object.
        if all(box_iou(region["bbox_norm"], r["bbox_norm"]) < 0.9 for r in selected):
            selected.append(region)
            if len(selected) == limit:
                break
    return selected


def prepare(
    root: Path,
    output: Path,
    docs: set[str],
    page_keys: set[PageKey],
    limit: int,
) -> None:
    """Export a pilot pool assembled before projecting the benchmark questions."""
    manifest, release_hash = _release(root)
    select_regions([], limit)
    pages = {
        p["page_id"]: p
        for p in _rows(root / "visual_pages.jsonl")
        if p["status"] == "rendered"
        and p["text_indexable"]
        and (_key(p) in page_keys if page_keys else p["doc_id"] in docs)
    }
    if not pages or len(pages) > MAX_PAGES:
        raise ValueError(f"pilot must contain 1 to {MAX_PAGES} common pages")
    pool_docs = {p["doc_id"] for p in pages.values()}
    if (page_keys and page_keys != {_key(p) for p in pages.values()}) or (
        not page_keys and docs != pool_docs
    ):
        raise ValueError("requested page or document absent from the common pool")
    regions = []
    for page_id, group in groupby(
        _rows(root / "visual_regions.jsonl"), key=lambda r: r["page_id"]
    ):
        if page_id in pages:
            page = pages[page_id]
            proposals = list(group)
            if len(proposals) != page["region_count"] or any(
                _key(r) != _key(page) or r["pdf_sha256"] != page["pdf_sha256"]
                for r in proposals
            ):
                raise ValueError(f"region provenance mismatch for {page_id}")
            regions.extend(select_regions(proposals, limit))
    docs_by_id = {d["doc_id"]: d for d in manifest["documents"]}
    sources = {}
    for p in pages.values():
        source = docs_by_id[p["doc_id"]]
        if p["pdf_sha256"] != source["pdf_sha256"]:
            raise ValueError(f"source provenance mismatch for {p['page_id']}")
        sources[p["doc_id"]] = source["source_filename"]
    queries = [
        {
            "id": row["id"],
            "question": row["question"],
            "top_k": 10,
            "allowed_docs": None,
        }
        for row in bank("visual")
        if row["doc_id"] in pool_docs
    ]
    if not queries:
        raise ValueError("no open development queries in selected documents")
    output.mkdir(parents=True, exist_ok=False)
    names = ("pages", "regions", "queries")
    for name, records in zip(names, (pages.values(), regions, queries), strict=True):
        write(output / f"{name}.jsonl", records)
    _json(
        output / "pilot.json",
        {
            "visual_manifest": release_hash,
            "files": {name: digest(output / f"{name}.jsonl") for name in names},
            "mode": "end_to_end_on_fixed_pilot_pool",
            "sources": sources,
            "limit_per_page": limit,
            "kinds_in_priority_order": KINDS,
            "rerank_depth": RERANK_DEPTH,
            "rerank_region_weight": RERANK_REGION_WEIGHT,
        },
    )


def _load(pilot: Path) -> tuple[Record, list[Record], list[Record], list[Record]]:
    config = json.loads((pilot / "pilot.json").read_bytes())
    data = {}
    for name in ("pages", "regions", "queries"):
        path = pilot / f"{name}.jsonl"
        if digest(path) != config["files"][name]:
            raise ValueError(f"pilot checksum mismatch for {name}")
        data[name] = read(path)
    index(data["queries"])
    return config, data["pages"], data["regions"], data["queries"]


def _hit(row: Record, value: float) -> Record:
    return {
        "doc_id": row["doc_id"],
        "page_num": row["page_num"],
        "page_id": row["page_id"],
        "pdf_sha256": row["pdf_sha256"],
        "score": value,
    }


def aggregate_regions(
    ranks: Iterable[tuple[str, float]], regions: dict[str, Record]
) -> list[Record]:
    """Group crop hits by physical page and retain the highest-ranked crop."""
    hits: dict[PageKey, Record] = {}
    for region_id, value in ranks:
        region = regions[region_id]
        key = _key(region)
        if key not in hits:
            hits[key] = dict(
                _hit(region, value),
                regions=[region["bbox_norm"]],
                region_ids=[region_id],
            )
    return list(hits.values())


def _rerank(pages: list[Record], crops: list[Record], k: int) -> list[Record]:
    by_page = {_key(p): p for p in pages}
    regions = {_key(r): r for r in crops}
    hits = fuse(pages, crops, weight=RERANK_REGION_WEIGHT, depth=RERANK_DEPTH)
    return [
        dict(regions.get(_key(hit), by_page[_key(hit)]), score=hit["score"])
        for hit in hits[:k]
    ]


def retrieve(
    query: Record,
    pages: dict[str, Record],
    regions: dict[str, Record],
    find_pages: Search,
    find_regions: Search,
    query_ms: float = 0.0,
) -> dict[str, Record]:
    k = query["top_k"]
    source = query["allowed_docs"]
    page_ids = {
        key for key, row in pages.items() if source is None or row["doc_id"] in source
    }
    region_ids = {key for key, row in regions.items() if row["page_id"] in page_ids}
    start = perf_counter()
    full_hits = [
        _hit(pages[key], value)
        for key, value in find_pages(max(k, RERANK_DEPTH), page_ids)
    ]
    page_ms = (perf_counter() - start) * 1000
    start = perf_counter()
    from_regions = aggregate_regions(
        find_regions(len(region_ids), region_ids), regions
    )[:k]
    region_ms = (perf_counter() - start) * 1000
    start = perf_counter()
    shortlist = full_hits[:RERANK_DEPTH]
    shortlisted_ids = {p["page_id"] for p in shortlist}
    shortlisted_crops = {
        key for key in region_ids if regions[key]["page_id"] in shortlisted_ids
    }
    local = aggregate_regions(
        find_regions(len(shortlisted_crops), shortlisted_crops), regions
    )
    reranked = _rerank(shortlist, local, k)
    rerank_ms = page_ms + (perf_counter() - start) * 1000
    result = {}
    for name, hits, ms in zip(
        METHODS,
        (full_hits[:k], from_regions, reranked),
        (page_ms, region_ms, rerank_ms),
        strict=True,
    ):
        result[name] = {
            "id": query["id"],
            "hits": hits,
            "scope": sorted({pages[key]["doc_id"] for key in page_ids}),
            "retrieval_ms": query_ms + ms,
        }
        if name != "page":
            result[name]["grounding_evaluated"] = True
    return result


def _measurements(output: Path, runs: list[dict[str, Record]], profile: Record) -> None:
    for method in METHODS:
        run = output / method
        run.mkdir(parents=True, exist_ok=False)
        write(run / "predictions.jsonl", (r[method] for r in runs))
    _json(output / "profile.json", profile)


def _bm25(
    texts: dict[str, str],
) -> Callable[[str, int, set[str]], list[tuple[str, float]]]:
    tokenized = [
        (key, tokens) for key, text in texts.items() if (tokens := tokenize(text))
    ]
    bm25 = BM25Okapi([tokens for _, tokens in tokenized]) if tokenized else None
    items = {key: i for i, (key, _) in enumerate(tokenized)}

    def search(query: str, k: int, allowed: set[str]) -> list[tuple[str, float]]:
        tokens = tokenize(query)
        terms = set(tokens)
        candidates = [
            (key, items[key])
            for key in sorted(allowed & items.keys())
            if not terms.isdisjoint(tokenized[items[key]][1])
        ]
        if not k or bm25 is None or not candidates:
            return []
        scores = bm25.get_batch_scores(tokens, [i for _, i in candidates])
        return sorted(
            (
                (key, float(score))
                for (key, _), score in zip(candidates, scores, strict=True)
            ),
            key=lambda hit: (-hit[1], hit[0]),
        )[:k]

    return search


def _text_for_documents(
    sources: dict, pages: list[Record], regions: list[Record], root: Path
) -> tuple[dict[str, str], dict[str, str]]:
    import pymupdf

    full_text = {}
    crop_text = {}
    by_page = defaultdict(list)
    for region in regions:
        by_page[region["page_id"]].append(region)
    for doc, records in groupby(sorted(pages, key=_key), key=lambda p: p["doc_id"]):
        rows = list(records)
        path = (root / sources[doc]).resolve()
        if (
            not path.is_relative_to(root.resolve())
            or digest(path) != rows[0]["pdf_sha256"]
        ):
            raise ValueError(f"incorrect source PDF for {doc}")
        with pymupdf.open(path) as pdf:
            for item in rows:
                page = pdf[item["page_num"] - 1]
                full_text[item["page_id"]] = page.get_text()
                for region in by_page[item["page_id"]]:
                    clip = pymupdf.Rect(region["bbox_pt"]) * page.derotation_matrix
                    crop_text[region["region_id"]] = page.get_text(clip=clip)
    return full_text, crop_text


def text_run(pilot: Path, output: Path, pdf_root: Path) -> None:
    from threadpoolctl import threadpool_limits

    config, pages, regions, queries = _load(pilot)
    page_map = {p["page_id"]: p for p in pages}
    region_map = {r["region_id"]: r for r in regions}
    with threadpool_limits(limits=1):
        start = perf_counter()
        texts, crops = _text_for_documents(config["sources"], pages, regions, pdf_root)
        extracted = perf_counter()
        search_pages, search_crops = _bm25(texts), _bm25(crops)
        indexed = perf_counter()
        runs = [
            retrieve(
                q,
                page_map,
                region_map,
                lambda k, allowed, text=q["question"]: search_pages(text, k, allowed),
                lambda k, allowed, text=q["question"]: search_crops(text, k, allowed),
            )
            for q in queries
        ]
        end = perf_counter()
    _measurements(
        output,
        runs,
        {
            "pilot_sha256": digest(pilot / "pilot.json"),
            "method": "BM25Okapi on native PDF text with positive lexical overlap",
            "threads": 1,
            "pages": len(pages),
            "regions": len(regions),
            "questions": len(queries),
            "nonempty_page_tokens": sum(
                bool(tokenize(text)) for text in texts.values()
            ),
            "nonempty_region_tokens": sum(
                bool(tokenize(text)) for text in crops.values()
            ),
            "page_text_bytes": sum(len(text.encode()) for text in texts.values()),
            "region_text_bytes": sum(len(text.encode()) for text in crops.values()),
            "pymupdf": version("pymupdf"),
            "rank_bm25": version("rank-bm25"),
            "extract_s": extracted - start,
            "index_s": indexed - extracted,
            "search_all_s": end - indexed,
        },
    )


def visual_run(args: argparse.Namespace) -> None:
    import torch

    if args.encoder == "colpali":
        from .colpali import Encoder
    else:
        from .colqwen import Encoder
    if args.batch_size < 1:
        raise ValueError("batch size must be positive")
    config, pages, regions, queries = _load(args.pilot)
    if digest(args.root / "visual_manifest.json") != config["visual_manifest"]:
        raise ValueError("visual release changed since the pilot export")
    torch.manual_seed(42)
    start = perf_counter()
    encoder = Encoder(args.device, args.dtype, cache_only=True)
    loaded = perf_counter()
    page_map = {p["page_id"]: p for p in pages}
    region_map = {r["region_id"]: r for r in regions}
    adapted = {
        key: dict(
            region, image_path=region["crop_path"], image_sha256=region["crop_sha256"]
        )
        for key, region in region_map.items()
    }
    identity = {
        "model": encoder.model,
        "revision": encoder.revision,
        "parameters": encoder.parameters,
        "pilot_sha256": digest(args.pilot / "pilot.json"),
    }
    cache = args.cache or args.output / "index"
    page_index = Index(cache / "page", identity | {"item": "page"})
    crop_index = Index(cache / "crop", identity | {"item": "crop"})
    build(page_index, page_map, encoder, args.root, args.batch_size)
    page_end = perf_counter()
    build(crop_index, adapted, encoder, args.root, args.batch_size)
    crop_end = perf_counter()
    runs = []
    for q in queries:
        query_start = perf_counter()
        (vector,) = encoder.queries([q["question"]])
        runs.append(
            retrieve(
                q,
                page_map,
                region_map,
                lambda k, allowed, embedding=vector: page_index.search(
                    embedding, k, allowed, args.device
                ),
                lambda k, allowed, embedding=vector: crop_index.search(
                    embedding, k, allowed, args.device
                ),
                1000 * (perf_counter() - query_start),
            )
        )
    end = perf_counter()
    _measurements(
        args.output,
        runs,
        identity
        | {
            "device": args.device,
            "batch_size": args.batch_size,
            "pages": len(pages),
            "regions": len(regions),
            "questions": len(queries),
            "load_s": loaded - start,
            "page_index_s": page_end - loaded,
            "crop_index_s": crop_end - page_end,
            "search_all_s": end - crop_end,
            "index_bytes": sum(
                p.stat().st_size for p in cache.rglob("*") if p.is_file()
            ),
            "peak_cuda_allocated": (
                torch.cuda.max_memory_allocated() if args.device == "cuda" else None
            ),
        },
    )


def coverage(root: Path, limit: int) -> Record:
    """Evaluate proposal geometry on open development annotations after selection."""
    select_regions([], limit)
    manifest, release_hash = _release(root)
    boxes = defaultdict(set)
    for q in bank("visual"):
        for evidence_set in q["evidence_sets"]:
            for e in evidence_set:
                if e["type"] != "text" and e.get("bbox") is not None:
                    boxes[_key(e)].add((e["type"], tuple(e["bbox"])))
    counts = defaultdict(Counter)
    totals: Counter = Counter()
    for key, group in groupby(_rows(root / "visual_regions.jsonl"), key=_key):
        if key not in boxes:
            continue
        proposals = list(group)
        crop_rows = list(visual_crops(proposals))
        chosen = select_regions(crop_rows, limit)
        strata = boxes.pop(key)
        for kind, bbox in strata:
            totals[kind] += 1
            for label, rows in zip(
                ("any", "visual_crop", "selected"),
                (proposals, crop_rows, chosen),
                strict=True,
            ):
                overlap = max(
                    (box_iou(bbox, r["bbox_norm"]) for r in rows), default=0.0
                )
                counts[kind][f"{label}_at_50"] += int(overlap >= 0.5)
                counts[kind][f"{label}_at_30"] += int(overlap >= 0.3)
    for unrepresented in boxes.values():
        totals.update(kind for kind, _ in unrepresented)
    total_matched = Counter()
    for values in counts.values():
        total_matched.update(values)
    return {
        "visual_manifest": release_hash,
        "release_region_count": sum(manifest["region_kinds"].values()),
        "release_kinds": manifest["region_kinds"],
        "cap": limit,
        "n": sum(totals.values()),
        "matched": total_matched,
        "by_type": {
            kind: {"n": total, **counts[kind]} for kind, total in sorted(totals.items())
        },
    }


def evaluate(pilot: Path, output: Path) -> None:
    _, pages, _, queries = _load(pilot)
    gold = index(bank("visual"))
    profile = json.loads((output / "profile.json").read_bytes())
    if profile["pilot_sha256"] != digest(pilot / "pilot.json"):
        raise ValueError("run refers to another pilot")
    rows = [gold[q["id"]] for q in queries]
    runs = {}
    for method in METHODS:
        path = output / method
        predictions = read(path / "predictions.jsonl")
        runs[method] = predictions
        report(
            rows,
            predictions,
            path,
            pages={_key(p) for p in pages},
        )
    results = {
        f"{right}_minus_{left}": compare(rows, runs[left], runs[right])
        for left, right in (
            ("page", "region"),
            ("page", "rerank"),
            ("region", "rerank"),
        )
    }
    (output / "paired.json").write_text(encode(results) + "\n", encoding="utf-8")


def _page_argument(value: str) -> PageKey:
    try:
        doc, number = value.split(":")
        return doc, int(number)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected MAN-number:physical-page") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    export = commands.add_parser("prepare")
    export.add_argument("output", type=Path)
    export.add_argument("--root", type=Path, default=VISUAL)
    scope = export.add_mutually_exclusive_group()
    scope.add_argument("--docs", nargs="+", default=DOCS)
    scope.add_argument("--pages", nargs="+", type=_page_argument)
    export.add_argument("--per-page", type=int, default=4)
    audit = commands.add_parser("coverage")
    audit.add_argument("output", type=Path)
    audit.add_argument("--root", type=Path, default=VISUAL)
    audit.add_argument("--per-page", type=int, default=4)
    lexical = commands.add_parser("text")
    visual = commands.add_parser("visual")
    evaluation = commands.add_parser("evaluate")
    for command in (lexical, visual, evaluation):
        command.add_argument("pilot", type=Path)
        command.add_argument("output", type=Path)
    lexical.add_argument(
        "--pdf-root", type=Path, default=ROOT / "data/raw/drive_manuals"
    )
    visual.add_argument("--root", type=Path, default=VISUAL)
    visual.add_argument("--cache", type=Path)
    visual.add_argument("--encoder", choices=("colpali", "colqwen"), required=True)
    visual.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    visual.add_argument(
        "--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16"
    )
    visual.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(
            args.root, args.output, set(args.docs), set(args.pages or []), args.per_page
        )
    elif args.action == "coverage":
        args.output.parent.mkdir(parents=True, exist_ok=True)
        _json(args.output, coverage(args.root, args.per_page))
    elif args.action == "text":
        text_run(args.pilot, args.output, args.pdf_root)
    elif args.action == "visual":
        visual_run(args)
    else:
        evaluate(args.pilot, args.output)


if __name__ == "__main__":
    main()
