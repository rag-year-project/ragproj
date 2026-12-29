"""Budgeted multimodal context with physical-page provenance."""

from __future__ import annotations

import base64
import re
from hashlib import sha256
from io import BytesIO
from itertools import zip_longest
from math import ceil, floor, sqrt
from pathlib import Path
from typing import TYPE_CHECKING

from .inputs import encode
from .metrics import Record

if TYPE_CHECKING:
    from PIL.Image import Image as PILImage

type PageKey = tuple[str, int]
type Box = tuple[float, float, float, float]


def _key(source: Record) -> PageKey:
    doc, page = source["doc_id"], source["page_num"]
    if not isinstance(doc, str) or not doc or doc.strip() != doc:
        raise ValueError(f"Invalid document ID: {doc!r}")
    if type(page) is not int or page < 1:
        raise ValueError(f"Invalid physical page number: {page!r}")
    return doc, page


def _regions(source: Record) -> list[Box]:
    regions = source.get("regions", [])
    if not isinstance(regions, list):
        raise TypeError("regions must be a list of normalized boxes")
    boxes = []
    for box in regions:
        if (
            not isinstance(box, (list, tuple))
            or len(box) != 4
            or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in box)
            or not (box[0] < box[2] and box[1] < box[3])
        ):
            raise ValueError(f"Invalid normalized crop box: {box!r}")
        x0, y0, x1, y1 = map(float, box)
        boxes.append((x0, y0, x1, y1))
    return list(dict.fromkeys(boxes))


def _fair_share(capacities: list[int], budget: int) -> list[int]:
    """Split a budget evenly and redistribute unused capacity in retrieval order."""
    shares = [0] * len(capacities)
    active = [i for i, capacity in enumerate(capacities) if capacity > 0]
    while active and budget:
        quota, extra = divmod(budget, len(active))
        next_active = []
        for rank, i in enumerate(active):
            capacity = capacities[i] - shares[i]
            take = min(capacity, quota + (rank < extra))
            shares[i] += take
            budget -= take
            if take < capacity:
                next_active.append(i)
        active = next_active
    return shares


def _source_image(entry: Record, page: Record, root: Path) -> PILImage:
    from PIL import Image

    relative = entry["image_path"]
    digest = entry.get("image_sha256")
    if (
        page.get("status") != "rendered"
        or relative != page.get("image_path")
        or not isinstance(digest, str)
        or digest != page.get("image_sha256")
    ):
        raise ValueError(f"Image reference disagrees with manifest: {page['page_id']}")
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root):
        raise ValueError(f"Image path leaves the visual corpus: {relative}")
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Image digest disagrees with manifest: {page['page_id']}")
    with Image.open(BytesIO(data)) as image:
        return image.convert("RGB")


def _jpeg_data_url(source: PILImage, budget: int, box: Box | None = None) -> str:
    from PIL.Image import Resampling

    image = source
    if box is not None:
        left, top, right, bottom = box
        image = image.crop(
            (
                floor(left * image.width),
                floor(top * image.height),
                ceil(right * image.width),
                ceil(bottom * image.height),
            )
        )
    if image.width * image.height > budget:
        scale = sqrt(budget / (image.width * image.height))
        width, height = (
            max(1, floor(image.width * scale)),
            max(1, floor(image.height * scale)),
        )
        if width * height > budget:
            if width >= height:
                width = budget // height
            else:
                height = budget // width
        image = image.resize((width, height), Resampling.LANCZOS)
    out = BytesIO()
    image.save(out, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode("ascii")


def _evidence(
    page: Record,
    kind: str,
    *,
    text: str = "",
    image_url: str | None = None,
    box: Box | None = None,
) -> Record:
    page_id = page["page_id"]
    region_id = (
        f"{page_id}:predicted:{sha256(encode(box).encode()).hexdigest()[:20]}"
        if box is not None
        else None
    )
    return {
        "kind": kind,
        "doc_id": page["doc_id"],
        "page_num": page["page_num"],
        "page_id": page_id,
        "pdf_sha256": page["pdf_sha256"],
        "visual_id": (region_id or page_id) if image_url is not None else None,
        "bbox": list(box) if box is not None else None,
        "text": text,
        "image_url": image_url,
        "image_sha256": page["image_sha256"] if image_url is not None else None,
        "region_id": region_id,
    }


def build(
    record: Record,
    pages: dict[PageKey, Record],
    root: Path,
    *,
    max_pages: int = 2,
    max_chars: int = 2400,
    max_pixels: int = 800_000,
    max_images: int = 4,
) -> list[Record]:
    """Build scoped text, full pages, and predicted crops in retrieval order."""
    limits = (max_pages, max_chars, max_pixels, max_images)
    if any(type(n) is not int or n < 0 for n in limits):
        raise ValueError("Context budgets must be nonnegative integers")

    root = root.resolve()
    selected = record["contexts"][:max_pages]
    keys = [_key(entry) for entry in selected]
    if len(set(keys)) != len(keys):
        raise ValueError("Context contains a repeated physical page")
    sources = []
    texts = []
    for key, entry in zip(keys, selected, strict=True):
        page = pages.get(key)
        if (
            page is None
            or _key(page) != key
            or not isinstance(page.get("page_id"), str)
            or not page["page_id"]
            or not isinstance(page.get("pdf_sha256"), str)
            or not re.fullmatch(r"[a-f0-9]{64}", page["pdf_sha256"])
        ):
            raise ValueError(f"Missing or invalid physical-page provenance: {key}")
        text = entry.get("text", "")
        if not isinstance(text, str):
            raise TypeError(f"Context text must be a string: {key}")
        sources.append(page)
        texts.append(text if text.strip() else "")

    text_shares = _fair_share([len(text) for text in texts], max_chars)
    available_images = min(max_images, max_pixels)
    image_indices = [i for i, entry in enumerate(selected) if "image_path" in entry][
        :available_images
    ]
    regions_per_image = [_regions(selected[i]) for i in image_indices]
    crop_candidates = [
        (i, box)
        for boxes in zip_longest(*regions_per_image)
        for i, box in zip(image_indices, boxes, strict=True)
        if box is not None
    ][: available_images - len(image_indices)]
    # Reserve three quarters of the available pixels for full pages.
    crop_budget = min(max_pixels // 4, max_pixels - len(image_indices))
    crop_candidates = crop_candidates[: max(0, crop_budget)]
    if not crop_candidates:
        crop_budget = 0
    page_shares = dict(
        zip(
            image_indices,
            _fair_share([max_pixels] * len(image_indices), max_pixels - crop_budget),
            strict=True,
        )
    )
    crop_shares = _fair_share([crop_budget] * len(crop_candidates), crop_budget)
    crops_by_image: dict[int, list[tuple[Box, int]]] = {}
    for (i, box), budget in zip(crop_candidates, crop_shares, strict=True):
        crops_by_image.setdefault(i, []).append((box, budget))

    out: list[Record] = []
    for i, (entry, page) in enumerate(zip(selected, sources, strict=True)):
        if text_shares[i]:
            out.append(_evidence(page, "text", text=texts[i][: text_shares[i]]))
        if i not in page_shares:
            continue
        with _source_image(entry, page, root) as image:
            out.append(
                _evidence(page, "page", image_url=_jpeg_data_url(image, page_shares[i]))
            )
            for box, budget in crops_by_image.get(i, []):
                out.append(
                    _evidence(
                        page,
                        "crop",
                        image_url=_jpeg_data_url(image, budget, box),
                        box=box,
                    )
                )
    return [{"id": f"E{i}", **evidence} for i, evidence in enumerate(out, start=1)]
