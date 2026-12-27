"""Extract and materialize visual regions with auditable PDF geometry."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pymupdf

BOX = tuple[float, float, float, float]
MAX_TABLE_PATHS = 400
MAX_TABLE_ITEMS = 2500
MAX_CLUSTER_PATHS = 500
CAPTION = re.compile(
    r"^(?:fig(?:ure)?\.?|рис(?:унок)?\.?|abb(?:ildung)?\.?|table|таблица|"
    r"diagram|схема|chart|график)\s*(?:№\s*)?\d",
    re.IGNORECASE,
)
LABEL = re.compile(r"(?:[A-ZА-Я]{1,3}[-.]?\d{1,3}|\d{1,2}|[A-ZА-Я])\.?")
COLORS = {
    "table": (26, 160, 92),
    "diagram": (235, 135, 0),
    "plot": (182, 91, 214),
    "vector_graphic": (160, 85, 40),
    "embedded_image": (200, 45, 50),
    "text_block": (45, 110, 220),
    "caption": (0, 157, 168),
    "label": (215, 72, 131),
}


@dataclass(frozen=True)
class Candidate:
    kind: str
    box: pymupdf.Rect
    method: str
    evidence_level: str
    attributes: dict[str, Any] = field(default_factory=dict)


def _visible(rect: pymupdf.Rect, page: pymupdf.Page) -> pymupdf.Rect:
    """Map unrotated crop-relative page coordinates to the rendered viewport."""
    return (rect * page.rotation_matrix) & page.rect


def _normalized(rect: pymupdf.Rect, bounds: pymupdf.Rect) -> BOX:
    return (
        (rect.x0 - bounds.x0) / bounds.width,
        (rect.y0 - bounds.y0) / bounds.height,
        (rect.x1 - bounds.x0) / bounds.width,
        (rect.y1 - bounds.y0) / bounds.height,
    )


def pixel_box(box: BOX, width: int, height: int) -> list[int]:
    """Enclose the normalized viewport rectangle on a half-open pixel grid."""
    return [
        max(0, math.floor(box[0] * width)),
        max(0, math.floor(box[1] * height)),
        min(width, math.ceil(box[2] * width)),
        min(height, math.ceil(box[3] * height)),
    ]


def _text_candidates(page: pymupdf.Page) -> list[Candidate]:
    flags = pymupdf.TEXTFLAGS_BLOCKS & ~pymupdf.TEXT_PRESERVE_IMAGES
    result = []
    for *bbox, text, _, block_type in page.get_text("blocks", flags=flags):
        if block_type != 0 or not (text := text.strip()):
            continue
        if CAPTION.match(text):
            kind, method, level = "caption", "text_prefix", "heuristic"
        elif LABEL.fullmatch(text):
            kind, method, level = "label", "short_text_pattern", "heuristic"
        else:
            kind, method, level = "text_block", "pdf_text_block", "pdf_object"
        result.append(Candidate(kind, pymupdf.Rect(bbox), method, level))
    return result


def _image_candidates(page: pymupdf.Page, *, load_xrefs: bool) -> list[Candidate]:
    images = []
    for item in page.get_image_info(xrefs=load_xrefs):
        rect = pymupdf.Rect(item["bbox"])
        if rect.is_empty:
            continue
        attributes = {
            "image_width_px": item["width"],
            "image_height_px": item["height"],
            "image_role_candidate": (
                "page_background_or_scan"
                if _visible(rect, page).get_area() >= 0.8 * page.rect.get_area()
                else "illustration"
            ),
        }
        if item.get("xref"):
            attributes["pdf_image_xref"] = item["xref"]
        images.append(
            Candidate(
                "embedded_image", rect, "pdf_image_occurrence", "pdf_object", attributes
            )
        )
    return images


def _axes(paths: list[dict]) -> tuple[list[BOX], list[BOX], int]:
    horizontal, vertical = [], []
    rectangles = 0
    for path in paths:
        for item in path["items"]:
            if item[0] == "l":
                p1, p2 = item[1:]
                x0, x1 = sorted((p1.x, p2.x))
                y0, y1 = sorted((p1.y, p2.y))
                if y1 - y0 <= 0.6 and x1 - x0 >= 8:
                    horizontal.append((x0, y0, x1, y1))
                elif x1 - x0 <= 0.6 and y1 - y0 >= 8:
                    vertical.append((x0, y0, x1, y1))
            elif item[0] == "re":
                rectangles += 1
    return horizontal, vertical, rectangles


def _tables(page: pymupdf.Page, paths: list[dict]) -> tuple[list[Candidate], str]:
    if not paths:
        return [], "no_vector_paths"
    if page.rotation:
        # The table finder derotates the content stream internally, so its
        # coordinates are not covered by the same rotation contract.
        return [], "skipped_rotated_page"
    if (
        len(paths) > MAX_TABLE_PATHS
        or sum(len(path["items"]) for path in paths) > MAX_TABLE_ITEMS
    ):
        return [], "skipped_complex_page"
    horizontal, vertical, rectangles = _axes(paths)
    if not rectangles and (len(horizontal) < 2 or len(vertical) < 2):
        return [], "no_grid_axes"
    output = page.find_tables(strategy="lines_strict", paths=paths, use_layout=False)
    if output is None:
        return [], "detector_error"
    return [
        Candidate(
            "table",
            pymupdf.Rect(table.bbox),
            "pymupdf_lines_strict",
            "heuristic",
            {"rows_candidate": table.row_count, "columns_candidate": table.col_count},
        )
        for table in output.tables
        if table.row_count >= 2 and table.col_count >= 2
    ], "ok"


def _vector_kind(rect: pymupdf.Rect, paths: list[dict]) -> tuple[str, str]:
    horizontal, vertical, rectangles = _axes(paths)
    # A plot signature requires two long perpendicular paths near the lower
    # and left edges, plus separate marks inside the bounding box.
    x_slack, y_slack = rect.width * 0.15, rect.height * 0.15
    lower_axes = [
        h
        for h in horizontal
        if h[2] - h[0] >= 0.65 * rect.width and h[1] >= rect.y1 - y_slack
    ]
    left_axes = [
        v
        for v in vertical
        if v[3] - v[1] >= 0.65 * rect.height and v[0] <= rect.x0 + x_slack
    ]
    if (
        len(paths) >= 3
        and not rectangles
        and any(
            abs(h[0] - v[0]) <= 3 and abs(h[1] - v[3]) <= 3
            for h in lower_axes
            for v in left_axes
        )
    ):
        return "plot", "vector_axes_with_marks"
    if len(paths) >= 3 and rectangles >= 2 and (horizontal or vertical):
        return "diagram", "vector_boxes_and_lines"
    return "vector_graphic", "nearby_vector_paths"


def _bands(boxes: list[BOX], axis: int):
    """Split at whitespace on one axis without pairwise path comparisons."""
    group = []
    end = -math.inf
    for box in sorted(boxes, key=lambda value: value[axis]):
        if group and box[axis] > end + 5:
            yield group
            group = []
        group.append(box)
        end = max(end, box[axis + 2])
    if group:
        yield group


def _dense_vectors(viewport: pymupdf.Rect, paths: list[dict]) -> list[Candidate]:
    """Coarse O(n log n) horizontal bands followed by column splits."""
    area = viewport.get_area()
    boxes = [
        tuple(rect) for path in paths if (rect := path["rect"]).get_area() < 0.96 * area
    ]
    result = []
    for band in _bands(boxes, 1):
        for group in _bands(band, 0):
            if len(group) < 8:
                continue
            box = (
                pymupdf.Rect(
                    min(b[0] for b in group),
                    min(b[1] for b in group),
                    max(b[2] for b in group),
                    max(b[3] for b in group),
                )
                & viewport
            )
            if min(box.width, box.height) >= 36 and box.get_area() < 0.96 * area:
                result.append(
                    Candidate(
                        "vector_graphic",
                        box,
                        "dense_vector_bands",
                        "heuristic",
                        {"path_count": len(group)},
                    )
                )
    return result


def _vector_candidates(
    page: pymupdf.Page, paths: list[dict], tables: list[Candidate]
) -> tuple[list[Candidate], str]:
    if not paths:
        return [], "no_vector_paths"
    viewport = page.rect * page.derotation_matrix
    if len(paths) > MAX_CLUSTER_PATHS:
        return _dense_vectors(viewport, paths), "dense_vector_bands"
    result = []
    for box in page.cluster_drawings(
        clip=viewport, drawings=paths, x_tolerance=5.0, y_tolerance=5.0
    ):
        if box.width < 18 or box.height < 18:
            continue
        area = box.get_area()
        if area >= 0.96 * viewport.get_area():
            continue
        if any(
            (box & table.box).get_area() >= 0.85 * max(area, table.box.get_area())
            for table in tables
        ):
            continue
        members = [path for path in paths if box.contains(path["rect"])]
        kind, method = _vector_kind(box, members)
        result.append(
            Candidate(kind, box, method, "heuristic", {"path_count": len(members)})
        )
    return result, "ok"


def _store(
    root: Path,
    relative_path: Path,
    blob: bytes,
    prefix: str,
) -> dict[str, str]:
    target = root / relative_path
    target.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        f"{prefix}_path": relative_path.as_posix(),
        f"{prefix}_sha256": hashlib.sha256(blob).hexdigest(),
    }
    # XObjects are shared across pages and processes. A Windows reader can
    # hold the destination open while another worker encounters the same data.
    if prefix == "embedded" and target.is_file() and target.read_bytes() == blob:
        return metadata
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(blob)
            stream.close()
            try:
                os.replace(temporary, target)
            except PermissionError:
                if (
                    prefix != "embedded"
                    or not target.is_file()
                    or target.read_bytes() != blob
                ):
                    raise
        finally:
            temporary.unlink(missing_ok=True)
    return metadata


def _crop(root: Path, source: pymupdf.Pixmap, region: dict[str, Any]) -> dict[str, str]:
    rect = pymupdf.IRect(region["bbox_px"])
    dest = pymupdf.Pixmap(pymupdf.csRGB, rect, False)
    dest.copy(source, rect)
    path = Path("regions", region["page_id"], f"{region['region_id']}.png")
    return _store(root, path, dest.tobytes("png"), "crop")


def _original_image(
    page: pymupdf.Page, root: Path, region: dict[str, Any], xref: int
) -> dict[str, str]:
    original = page.parent.extract_image(xref)
    if not original:
        return {"embedded_status": "unavailable"}
    # Individual XObjects are RGB/grayscale/etc. data in original orientation.
    # Their transparency and placement are captured in the raster page crop.
    blob = original["image"]
    digest = hashlib.sha256(blob).hexdigest()
    relative = Path("embedded", digest[:2], f"{digest}.{original['ext']}")
    return _store(root, relative, blob, "embedded")


def _overlay(
    root: Path,
    image: pymupdf.Pixmap,
    page_id: str,
    regions: list[dict[str, Any]],
) -> dict[str, str]:
    for region in regions:
        x0, y0, x1, y1 = region["bbox_px"]
        color = COLORS[region["kind"]]
        for border in (
            (x0, y0, x1, min(y0 + 2, y1)),
            (x0, max(y1 - 2, y0), x1, y1),
            (x0, y0, min(x0 + 2, x1), y1),
            (max(x1 - 2, x0), y0, x1, y1),
        ):
            image.set_rect(pymupdf.IRect(border), color)
    return _store(
        root, Path("overlays", f"{page_id}.png"), image.tobytes("png"), "overlay"
    )


def extract_regions(
    page: pymupdf.Page,
    root: Path,
    record: dict[str, Any],
    *,
    crops: bool,
    overlay: bool,
) -> list[dict[str, Any]]:
    """Return region records and attach detector status to the page record.

    PDF point boxes use the visible crop box and top-left origin. Normalized
    boxes occupy [0, 1] on each axis. Pixel boxes refer to the persisted raster.
    Region IDs depend on the PDF region, independently of raster settings.
    """
    origin = {
        key: record[key] for key in ("page_id", "doc_id", "page_num", "pdf_sha256")
    }
    width, height = record["width_px"], record["height_px"]
    text = _text_candidates(page)
    images = _image_candidates(page, load_xrefs=crops)
    paths = page.get_drawings()
    tables, table_status = _tables(page, paths)
    vectors, vector_status = _vector_candidates(page, paths, tables)
    diagnostics = {"tables": table_status, "vectors": vector_status}
    by_id = {}
    for item in [*text, *images, *tables, *vectors]:
        box = _visible(item.box, page)
        if box.is_empty or not all(math.isfinite(coord) for coord in box):
            continue
        points = tuple(box)
        norm = _normalized(box, page.rect)
        key = json.dumps(
            [item.kind, item.method, [round(coord, 4) for coord in points]]
        )
        region_id = (
            f"{origin['page_id']}_r{hashlib.sha256(key.encode()).hexdigest()[:20]}"
        )
        by_id.setdefault(
            region_id,
            {
                **origin,
                "region_id": region_id,
                "kind": item.kind,
                "method": item.method,
                "evidence_level": item.evidence_level,
                "bbox_pt": list(points),
                "bbox_norm": list(norm),
                "bbox_px": pixel_box(norm, width, height),
                **item.attributes,
            },
        )
    regions = sorted(
        by_id.values(), key=lambda item: (*item["bbox_norm"], item["region_id"])
    )
    source = None
    if crops:
        for region in regions:
            x0, y0, x1, y1 = region["bbox_px"]
            if region["kind"] in {"text_block", "label"} or min(x1 - x0, y1 - y0) < 16:
                continue
            if (xref := region.get("pdf_image_xref")) is not None:
                region.update(_original_image(page, root, region, xref))
            if (x1 - x0) * (y1 - y0) >= 0.96 * width * height:
                continue
            if source is None:
                source = pymupdf.Pixmap(str(root / record["image_path"]))
            region.update(_crop(root, source, region))
    if overlay:
        if source is None:
            source = pymupdf.Pixmap(str(root / record["image_path"]))
        diagnostics.update(_overlay(root, source, origin["page_id"], regions))
    record["layout"] = diagnostics
    return regions
