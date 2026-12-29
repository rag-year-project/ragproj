"""Index and search blind CP5 exports. Partial pilots cannot be imported as D."""

import argparse
import json
from importlib.metadata import version
from itertools import batched
from pathlib import Path
from time import perf_counter

from .inputs import digest, encode, fingerprint, index, read, write
from .multivector import Index
from .protocol import VISUAL


def inputs(path: Path):
    protocol = json.loads((path / "protocol.json").read_bytes())
    for name in ("queries", "index"):
        if digest(path / f"{name}.jsonl") != protocol[f"{name}_sha256"]:
            raise ValueError(f"{name} checksum mismatch")
    rows = read(path / "index.jsonl")
    pages = {p["page_id"]: p for p in rows}
    if (
        not pages
        or len(pages) != len(rows)
        or len({(p["doc_id"], p["page_num"]) for p in rows}) != len(rows)
    ):
        raise ValueError("Duplicate or missing page")
    return protocol, pages, index(read(path / "queries.jsonl"))


def page_image(page, root):
    from PIL import Image

    path = (root / page["image_path"]).resolve()
    if not path.is_relative_to(root.resolve()) or digest(path) != page["image_sha256"]:
        raise ValueError(page["page_id"])
    with Image.open(path) as src:
        return src.convert("RGB")


def build(store, pages, encoder, root, batch):
    seen = store.ids
    pending = [pid for pid in pages if pid not in seen]
    for ids in batched(pending, batch):
        images = [page_image(pages[key], root) for key in ids]
        try:
            vectors = encoder.images(images)
            store.append(list(ids), vectors)
        finally:
            for image in images:
                image.close()
    store.verify()
    return len(pending)


def search(store, pages, encoder, query, device, block):
    start = perf_counter()
    docs = query["allowed_docs"]
    allowed = {key for key, p in pages.items() if docs is None or p["doc_id"] in docs}
    (vector,) = encoder.queries([query["question"]])
    ranks = store.search(vector, query["top_k"], allowed, device, block)
    hits = [
        {
            "doc_id": pages[key]["doc_id"],
            "page_num": pages[key]["page_num"],
            "score": value,
        }
        for key, value in ranks
    ]
    return {
        "id": query["id"],
        "hits": hits,
        "retrieval_ms": 1000 * (perf_counter() - start),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["colpali", "colqwen"])
    parser.add_argument("export", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=VISUAL)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--dtype", choices=["bfloat16", "float32", "float16"])
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--block", type=int, default=2048)
    parser.add_argument("--pilot", type=Path, help="JSON with page_ids and query_ids")
    args = parser.parse_args()
    protocol, pages, queries = inputs(args.export)
    if args.batch < 1 or args.block < 1 or args.output.exists():
        parser.error("Use positive limits and a fresh output directory")
    total = len(pages)
    if args.pilot:
        spec = json.loads(args.pilot.read_bytes())
        pages = {k: pages[k] for k in spec["page_ids"]}
        queries = {k: queries[k] for k in spec["query_ids"]}
        if not pages or not queries:
            parser.error("Empty pilot")
    import psutil
    import torch

    if args.model == "colpali":
        from .colpali import Encoder
    else:
        from .colqwen import Encoder
    torch.manual_seed(42)
    start = perf_counter()
    dtype = args.dtype or ("float32" if args.device == "cpu" else "bfloat16")
    encoder = Encoder(args.device, dtype, not args.download)
    loaded = perf_counter()
    identity = {
        "model": encoder.model,
        "revision": encoder.revision,
        "visual_manifest": protocol["visual_manifest"],
        "torch": version("torch"),
        "transformers": version("transformers"),
        "pillow": version("pillow"),
        "parameters": encoder.parameters,
    }
    # The same visual release can extend common with the 51 remaining pages.
    store = Index(args.cache, identity)
    catalog = args.cache / "catalog.json"
    hashes = json.loads(catalog.read_bytes()) if catalog.exists() else {}
    if not store.ids <= hashes.keys():
        raise ValueError("Missing indexed page fingerprints")
    for key, page in pages.items():
        if hashes.setdefault(key, fingerprint(page)) != fingerprint(page):
            raise ValueError(f"Changed page {key}")
    temp = catalog.with_suffix(".tmp")
    temp.write_text(encode(hashes), encoding="utf-8")
    temp.replace(catalog)
    count = build(store, pages, encoder, args.root, args.batch)
    built = perf_counter()
    results = [
        search(store, pages, encoder, q, args.device, args.block)
        for q in queries.values()
    ]
    complete = perf_counter()
    size = sum(p.stat().st_size for p in args.cache.rglob("*") if p.is_file())
    mem = psutil.Process().memory_info()
    stats = {
        "load_s": loaded - start,
        "build_verify_s": built - loaded,
        "search_s": complete - built,
        "new_pages": count,
        "pages": len(pages),
        "index_pages": len(store.ids),
        "bytes": size,
        "estimated_pool_bytes": round(size * total / len(store.ids)),
        "estimated_build_s": (built - loaded) * total / count if count else None,
        "rss_bytes": mem.rss,
        "peak_rss_bytes": getattr(mem, "peak_wset", None),
        "peak_cuda_allocated": torch.cuda.max_memory_allocated()
        if args.device == "cuda"
        else None,
    }
    if stats["peak_rss_bytes"] is None:
        import resource

        stats["peak_rss_bytes"] = (
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        )
    params = dict(
        identity["parameters"],
        batch=args.batch,
        block=args.block,
        catalog_sha256=digest(catalog),
        timing="query encoding + search; excludes upstream routing",
    )
    config = dict(
        protocol,
        configuration="pilot" if args.pilot else "D",
        model=encoder.model,
        revision=encoder.revision,
        parameters=params,
        seed=42,
    )
    if args.pilot:
        config["pilot"] = spec
    args.output.mkdir(parents=True)
    for name, obj in [("config", config), ("profile", stats)]:
        (args.output / f"{name}.json").write_text(encode(obj) + "\n", encoding="utf-8")
    write(args.output / "hits.jsonl", results)
    print(encode(stats))


if __name__ == "__main__":
    main()
