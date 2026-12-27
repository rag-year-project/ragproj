"""Per-page checkpoints, ordered publication and content-addressed manifests."""

import hashlib
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import psutil
import pymupdf

from .corpus import SCHEMA_VERSION
from .pilot import SAMPLE
from .render import parallel_map, render_page


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def encode(value: object) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
    ).encode()


def save(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(encode(value))
    tmp.replace(path)


def config(
    dpi: int = 180, fmt: str = "jpeg", quality: int = 92, crops: bool = True
) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "pipeline_version": "1.0.0",
        "pymupdf": pymupdf.VersionBind,
        "mupdf": pymupdf.VersionFitz,
        "dpi": dpi,
        "format": fmt,
        "quality": quality if fmt == "jpeg" else None,
        "colorspace": "RGB",
        "alpha": False,
        "annots": True,
        "crops": crops,
        "overlays": [list(key) for key in SAMPLE],
    }


def artifacts(root: Path, row: dict):
    for key, value in row.items():
        if key.endswith("_path") and value is not None:
            path = root / value
            if (
                not path.resolve().is_relative_to(root.resolve())
                or digest(path) != row[key[:-5] + "_sha256"]
            ):
                raise ValueError(f"Invalid artifact: {value}")
            yield path
        elif isinstance(value, dict):
            yield from artifacts(root, value)


def checkpoint(root: Path, page: dict) -> Path:
    return root / ".cache" / f"{page['page_id']}.json"


def cached(file: Path, root: Path, source: dict, settings: dict) -> bool:
    try:
        bundle = json.loads(file.read_bytes())
        if bundle["checksum"] != hashlib.sha256(encode(bundle["payload"])).hexdigest():
            return False
        data = bundle["payload"]
        if data["source"] != source or data["config"] != settings:
            return False
        if data["page"]["layout"]["vectors"] not in {
            "ok",
            "no_vector_paths",
            "dense_vector_bands",
        }:
            return False
        for row in [data["page"], *data["regions"]]:
            list(artifacts(root, row))
        return True
    except (OSError, ValueError, TypeError, KeyError):
        return False


def process_document(job: tuple) -> tuple:
    from .layout import extract_regions

    doc, root, settings = job
    hits = 0
    errors = {}
    with pymupdf.open(doc["path"]) as pdf:
        for source in doc["pages"]:
            if source["status"] != "ready":
                continue
            file = checkpoint(root, source)
            if cached(file, root, source, settings):
                hits += 1
                continue
            try:
                page = pdf[source["page_num"] - 1]
                image = render_page(
                    page,
                    root,
                    source["page_id"],
                    settings["dpi"],
                    settings["format"],
                    settings["quality"] or 92,
                )
                row = dict(
                    source,
                    **image,
                    dpi=settings["dpi"],
                    format=settings["format"],
                    status="rendered",
                )
                overlay = [source["doc_id"], source["page_num"]] in settings["overlays"]
                regions = extract_regions(
                    page, root, row, crops=settings["crops"], overlay=overlay
                )
                row["region_count"] = len(regions)
                payload = {
                    "source": source,
                    "config": settings,
                    "page": row,
                    "regions": regions,
                }
                save(
                    file,
                    {
                        "payload": payload,
                        "checksum": hashlib.sha256(encode(payload)).hexdigest(),
                    },
                )
            except (OSError, RuntimeError, ValueError, OverflowError) as exc:
                errors[source["page_id"]] = f"{type(exc).__name__}: {exc}"
    memory = psutil.Process().memory_info()
    return hits, errors, getattr(memory, "peak_wset", memory.rss)


def public_docs(docs: list) -> list:
    return [
        {k: v for k, v in doc.items() if k not in ("path", "pages")} for doc in docs
    ]


def build(docs: list, root: Path, settings: dict, workers: int) -> dict:
    start = perf_counter()
    root.mkdir(exist_ok=True, parents=True)
    (root / "visual_corpus_audit.json").unlink(missing_ok=True)
    jobs = [(d, root, settings) for d in docs if d["status"] == "ready"]
    jobs.sort(key=lambda job: -len(job[0]["pages"]))
    hits = peak = 0
    errors = {}
    for count, issues, memory in parallel_map(process_document, jobs, workers):
        hits += count
        peak = max(peak, memory)
        errors.update(issues)
    pages = root / "visual_pages.jsonl"
    regions = root / "visual_regions.jsonl"
    statuses = Counter()
    kinds = Counter()
    with (
        pages.with_suffix(".tmp").open("wb") as out,
        regions.with_suffix(".tmp").open("wb") as boxes,
    ):
        for doc in docs:
            for source in doc["pages"]:
                if doc["status"] != "ready":
                    row = dict(source, status=doc["status"], reason=doc["reason"])
                elif source["status"] != "ready":
                    row = source
                elif source["page_id"] in errors:
                    row = dict(source, status="error", reason=errors[source["page_id"]])
                else:
                    payload = json.loads(checkpoint(root, source).read_bytes())[
                        "payload"
                    ]
                    row = payload["page"]
                    for region in payload["regions"]:
                        boxes.write(encode(region))
                        kinds[region["kind"]] += 1
                out.write(encode(row))
                statuses[row["status"]] += 1
    for target in (pages, regions):
        target.with_suffix(".tmp").replace(target)
    manifest = {
        "config": settings,
        "documents": public_docs(docs),
        "page_statuses": statuses,
        "region_kinds": kinds,
        "files": {f.name: digest(f) for f in (pages, regions)},
    }
    save(root / "visual_manifest.json", manifest)
    stats = {
        "seconds": perf_counter() - start,
        "workers": workers,
        "cache_hits": hits,
        "rendered": statuses["rendered"] - hits,
        "errors": errors,
        "max_worker_rss_bytes": peak,
        "manifest_sha256": digest(root / "visual_manifest.json"),
    }
    save(root / "last_build.json", stats)
    return stats
