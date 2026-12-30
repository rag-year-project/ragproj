"""Cross-check published JSONL against source PDFs, without using build caches."""

import json
import math
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import pymupdf
from PIL import Image

from .layout import COLORS, pixel_box
from .pipeline import artifacts, config, digest, public_docs, save


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def validate_box(region: dict, page: dict) -> None:
    key = region["region_id"]
    box = region["bbox_norm"]
    x, y, u, v = box
    require(0 <= x < u <= 1 and 0 <= y < v <= 1, key)
    sizes = [page["width_pt"], page["height_pt"]] * 2
    for pt, norm, size in zip(region["bbox_pt"], box, sizes, strict=True):
        require(math.isclose(pt, norm * size, abs_tol=1e-5), key)
    require(
        region["bbox_px"] == pixel_box(box, page["width_px"], page["height_px"]), key
    )


def check_image(page: dict, original: pymupdf.Page, root: Path, settings: dict) -> None:
    key = page["page_id"]
    rect = original.rect
    require(
        (page["width_pt"], page["height_pt"], page["rotation"])
        == (rect.width, rect.height, original.rotation),
        key,
    )
    require(
        page["dpi"] == settings["dpi"] and page["format"] == settings["format"], key
    )
    path = root / page["image_path"]
    suffix = "jpg" if settings["format"] == "jpeg" else "png"
    require(page["image_path"] == f"pages/{key}.{suffix}", key)
    require(page["bytes"] == path.stat().st_size, key)
    with Image.open(path) as image:
        require(
            image.size == (page["width_px"], page["height_px"])
            and image.mode == "RGB"
            and image.format.lower() == page["format"],
            key,
        )
        for points, pixels in zip((rect.width, rect.height), image.size):
            require(abs(points * page["dpi"] / 72 - pixels) <= 1, key)
    if [page["doc_id"], page["page_num"]] in settings["overlays"]:
        require(page["layout"]["overlay_path"] == f"overlays/{key}.png", key)
        with Image.open(root / page["layout"]["overlay_path"]) as overlay:
            require(overlay.size == (page["width_px"], page["height_px"]), key)


def check_crop(root: Path, page: dict, region: dict, enabled: bool) -> None:
    rid = region["region_id"]
    x, y, u, v = region["bbox_px"]
    eligible = (
        enabled
        and region["kind"] not in {"text_block", "label"}
        and min(u - x, v - y) >= 16
    )
    if eligible and "pdf_image_xref" in region:
        require(
            bool(region.get("embedded_path"))
            or region.get("embedded_status") == "unavailable",
            rid,
        )
    expected = (
        eligible and (u - x) * (v - y) < 0.96 * page["width_px"] * page["height_px"]
    )
    require(("crop_path" in region) == expected, rid)
    if expected:
        require(region["crop_path"] == f"regions/{page['page_id']}/{rid}.png", rid)
        with Image.open(root / region["crop_path"]) as crop:
            require(crop.size == (u - x, v - y), rid)


def audit(docs: list, root: Path) -> dict:
    (root / "visual_corpus_audit.json").unlink(missing_ok=True)
    manifest_path = root / "visual_manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    require(manifest["documents"] == public_docs(docs), "Source inventory changed")
    settings = manifest["config"]
    require(
        settings
        == config(
            settings["dpi"], settings["format"], settings["quality"], settings["crops"]
        ),
        "Unsupported config",
    )
    names = ["visual_pages.jsonl", "visual_regions.jsonl"]
    require(
        manifest["files"] == {name: digest(root / name) for name in names},
        "JSONL digest mismatch",
    )
    ids = set()
    page_ids = set()
    seen = set()
    sizes = Counter()
    counts = Counter()
    statuses = Counter()
    kinds = Counter()
    levels = Counter()
    tables = Counter()
    vectors = Counter()
    text = 0

    def verify_files(row: dict) -> None:
        for path in artifacts(root, row):
            if path not in seen:
                seen.add(path)
                folder = path.relative_to(root).parts[0]
                sizes[folder] += path.stat().st_size
                counts[folder] += 1

    with (root / names[0]).open("rb") as pages, (root / names[1]).open("rb") as regions:
        for doc in docs:
            ready = doc["status"] == "ready"
            with pymupdf.open(doc["path"]) if ready else nullcontext() as pdf:
                for source in doc["pages"]:
                    page = json.loads(next(pages, b"null"))
                    key = source["page_id"]
                    require(key not in page_ids and page is not None, key)
                    page_ids.add(key)
                    status = doc["status"] if not ready else source["status"]
                    expected = dict(
                        source,
                        status="rendered" if status == "ready" else status,
                        reason=source["reason"] if ready else doc["reason"],
                    )
                    require(
                        all(page[k] == v for k, v in expected.items()),
                        f"Source or status mismatch: {key}",
                    )
                    statuses[page["status"]] += 1
                    if status != "ready":
                        require(page == expected, key)
                        continue
                    text += int(page["text_indexable"])
                    verify_files(page)
                    check_image(page, pdf[page["page_num"] - 1], root, settings)
                    tables[page["layout"]["tables"]] += 1
                    vectors[page["layout"]["vectors"]] += 1
                    require(page["region_count"] >= 0, key)
                    for _ in range(page["region_count"]):
                        region = json.loads(next(regions, b"null"))
                        require(
                            region is not None
                            and all(
                                region[k] == page[k]
                                for k in ("doc_id", "page_id", "pdf_sha256", "page_num")
                            ),
                            key,
                        )
                        rid = region["region_id"]
                        require(rid.startswith(key + "_r") and rid not in ids, rid)
                        ids.add(rid)
                        require(
                            region["kind"] in COLORS
                            and region["method"]
                            and region["evidence_level"] in ("pdf_object", "heuristic"),
                            rid,
                        )
                        kinds[region["kind"]] += 1
                        levels[region["evidence_level"]] += 1
                        validate_box(region, page)
                        verify_files(region)
                        check_crop(root, page, region, settings["crops"])
        require(not pages.read(1) and not regions.read(1), "Unexpected trailing rows")
    require(
        statuses == manifest["page_statuses"] and kinds == manifest["region_kinds"],
        "Counts mismatch",
    )
    result = {
        "manifest_sha256": digest(manifest_path),
        "documents": Counter(d["status"] for d in docs),
        "page_statuses": statuses,
        "text_indexable": text,
        "visual_only": statuses["rendered"] - text,
        "regions": len(ids),
        "region_kinds": kinds,
        "evidence": levels,
        "files": counts,
        "bytes": sizes,
        "tables": tables,
        "vectors": vectors,
        "complete": all(s in ("rendered", "excluded") for s in statuses),
    }
    save(root / "visual_corpus_audit.json", result)
    return result
