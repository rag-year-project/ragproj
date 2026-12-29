"""Index and search blind CP5 exports. Partial pilots cannot be imported as D."""

import argparse
import json
import os
from contextlib import ExitStack
from importlib.metadata import version
from itertools import batched
from pathlib import Path
from time import perf_counter

from .inputs import digest, encode, fingerprint, index, read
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


def _progress(stage, done, total, start, previous=0):
    remaining = total - done
    eta = (
        "0s"
        if not remaining
        else f"{(perf_counter() - start) * remaining / (done - previous):.0f}s"
        if done > previous
        else "unknown"
    )
    print(f"{stage} {done}/{total} (ETA {eta})", flush=True)


def build(store, pages, encoder, root, batch, shard_pages=None, *, progress=False):
    seen = store.ids
    pending = [pid for pid in pages if pid not in seen]
    previous = len(pages) - len(pending)
    done = previous
    start = perf_counter()
    if progress:
        _progress("Index", done, len(pages), start, previous)
    for ids in batched(pending, shard_pages or batch):
        vectors = []
        for keys in batched(ids, batch):
            with ExitStack() as stack:
                images = [
                    stack.enter_context(page_image(pages[key], root)) for key in keys
                ]
                vectors.extend(encoder.images(images))
        store.append(list(ids), vectors)
        done += len(ids)
        if progress:
            _progress("Index", done, len(pages), start, previous)
    if progress:
        print("Verifying committed index shards", flush=True)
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


def _publish(path, content):
    draft = path.with_suffix(path.suffix + ".tmp")
    with draft.open("w", encoding="utf-8", newline="\n") as out:
        out.write(content)
        out.flush()
        os.fsync(out.fileno())
    draft.replace(path)


def _prepare_resume(output, identity):
    output.mkdir(parents=True, exist_ok=True)
    path = output / "resume.json"
    if path.exists():
        if json.loads(path.read_bytes()) != identity:
            raise ValueError(f"Resume settings changed in {output}")
    else:
        if any(p.name != "resume.json.tmp" for p in output.iterdir()):
            raise ValueError(f"Resume metadata missing in {output}")
        _publish(path, encode(identity) + "\n")
    complete = output / "complete.json"
    if complete.exists():
        names = ("config.json", "profile.json", "hits.jsonl")
        if json.loads(complete.read_bytes()) != {
            name: digest(output / name) for name in names
        }:
            raise ValueError(f"Completed search checksum mismatch in {output}")
        return True
    return False


def _search_queries(queries, search_one, checkpoint=None):
    results = {}
    if checkpoint is not None:
        checkpoint.mkdir(exist_ok=True)
        for number, query_id in enumerate(queries):
            path = checkpoint / f"{number:04d}.json"
            if path.exists():
                row = json.loads(path.read_bytes())
                if row["id"] != query_id:
                    raise ValueError(f"Query ID mismatch in {path}")
                results[query_id] = row
    previous = len(results)
    start = perf_counter()
    _progress("Search", previous, len(queries), start, previous)
    for number, (query_id, query) in enumerate(queries.items()):
        if query_id in results:
            continue
        row = search_one(query)
        if checkpoint is not None:
            _publish(checkpoint / f"{number:04d}.json", encode(row) + "\n")
        results[query_id] = row
        _progress("Search", len(results), len(queries), start, previous)
    return [results[query_id] for query_id in queries], previous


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
    parser.add_argument(
        "--shard-pages",
        type=int,
        help="encode in --batch chunks and commit this many pages per index shard",
    )
    parser.add_argument("--block", type=int, default=2048)
    parser.add_argument("--pilot", type=Path, help="JSON with page_ids and query_ids")
    parser.add_argument(
        "--resume", action="store_true", help="checkpoint completed queries in output"
    )
    args = parser.parse_args()
    protocol, pages, queries = inputs(args.export)
    shard_pages = args.batch if args.shard_pages is None else args.shard_pages
    if min(args.batch, args.block, shard_pages) < 1:
        parser.error("Use positive limits")
    if args.output.exists() and not args.resume:
        parser.error("Use a fresh output directory or --resume")
    total = len(pages)
    spec = None
    if args.pilot:
        spec = json.loads(args.pilot.read_bytes())
        pages = {k: pages[k] for k in spec["page_ids"]}
        queries = {k: queries[k] for k in spec["query_ids"]}
        if not pages or not queries:
            parser.error("Empty pilot")
    if args.model == "colpali":
        from .colpali import Encoder
    else:
        from .colqwen import Encoder
    dtype = args.dtype or ("float32" if args.device == "cpu" else "bfloat16")
    versions = {name: version(name) for name in ("torch", "transformers", "pillow")}
    if args.resume and _prepare_resume(
        args.output,
        {
            "format": "cp5-engine-resume-v1",
            "protocol": protocol,
            "pilot": spec,
            "model": Encoder.model,
            "revision": Encoder.revision,
            "versions": versions,
            "device": args.device,
            "dtype": dtype,
            "batch": args.batch,
            "block": args.block,
            "shard_pages": shard_pages,
            "cache": str(args.cache.resolve()),
            "root": str(args.root.resolve()),
        },
    ):
        print(f"Search already complete in {args.output}", flush=True)
        return

    import psutil
    import torch

    torch.manual_seed(42)
    start = perf_counter()
    print(f"Loading {Encoder.model} on {args.device} ({dtype})", flush=True)
    encoder = Encoder(args.device, dtype, not args.download)
    loaded = perf_counter()
    identity = {
        "model": encoder.model,
        "revision": encoder.revision,
        "visual_manifest": protocol["visual_manifest"],
        **versions,
        "parameters": encoder.parameters,
    }
    # The same visual release can extend common with the 51 remaining pages.
    store = Index(args.cache, identity)
    catalog = args.cache / "catalog.json"
    hashes = json.loads(catalog.read_bytes()) if catalog.exists() else {}
    if not store.ids <= hashes.keys():
        raise ValueError("Missing indexed page fingerprints")
    for key, page in pages.items():
        current_hash = fingerprint(page)
        if hashes.setdefault(key, current_hash) != current_hash:
            raise ValueError(f"Changed page {key}")
    _publish(catalog, encode(hashes))
    count = build(
        store, pages, encoder, args.root, args.batch, shard_pages, progress=True
    )
    built = perf_counter()
    results, reused = _search_queries(
        queries,
        lambda query: search(store, pages, encoder, query, args.device, args.block),
        args.output / "checkpoints" if args.resume else None,
    )
    complete = perf_counter()
    size = sum(p.stat().st_size for p in args.cache.rglob("*") if p.is_file())
    mem = psutil.Process().memory_info()
    stats = {
        "load_s": loaded - start,
        "build_verify_s": built - loaded,
        "search_s": complete - built,
        "reused_query_count": reused,
        "retrieval_ms_sum": sum(row["retrieval_ms"] for row in results),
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
        shard_pages=shard_pages,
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
    if not args.resume:
        args.output.mkdir(parents=True)
    for name, obj in [("config", config), ("profile", stats)]:
        _publish(args.output / f"{name}.json", encode(obj) + "\n")
    _publish(args.output / "hits.jsonl", "".join(encode(row) + "\n" for row in results))
    if args.resume:
        _publish(
            args.output / "complete.json",
            encode(
                {
                    name: digest(args.output / name)
                    for name in ("config.json", "profile.json", "hits.jsonl")
                }
            )
            + "\n",
        )
    print(encode(stats))


if __name__ == "__main__":
    main()
