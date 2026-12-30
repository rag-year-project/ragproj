"""Reproducible CPU rasterization and bounded process scheduling."""

from __future__ import annotations

import hashlib
import math
import multiprocessing
import os
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ProcessPoolExecutor
from itertools import islice
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile
from typing import TypedDict

import pymupdf

MAX_PAGE_PIXELS = 64_000_000
_EXTENSIONS = {"png": "png", "jpeg": "jpg"}


class RenderedPage(TypedDict):
    image_path: str
    image_sha256: str
    width_px: int
    height_px: int
    width_pt: float
    height_pt: float
    rotation: int
    bytes: int


def render_page(
    page: pymupdf.Page, root: Path, page_id: str, dpi: int, fmt: str, quality: int
) -> RenderedPage:
    """Render the full visible PDF page to RGB using its intrinsic rotation."""
    if type(dpi) is not int or dpi < 1:
        raise ValueError("dpi must be a positive integer")
    if fmt not in _EXTENSIONS:
        raise ValueError("image format must be png or jpeg")
    if fmt == "jpeg" and (type(quality) is not int or not 1 <= quality <= 100):
        raise ValueError("JPEG quality must be an integer from 1 to 100")
    if (
        not page_id
        or page_id in {".", ".."}
        or any(ord(char) < 32 or char in '<>:"/\\|?*' for char in page_id)
        or PureWindowsPath(page_id).is_reserved()
    ):
        raise ValueError(f"unsafe page_id for an image filename: {page_id!r}")

    width_pt, height_pt = page.rect.width, page.rect.height
    dimensions = (width_pt * (dpi / 72), height_pt * (dpi / 72))
    if any(not math.isfinite(side) or side <= 0 for side in dimensions):
        raise ValueError("invalid raster dimensions for PDF page")
    if math.ceil(dimensions[0]) * math.ceil(dimensions[1]) > MAX_PAGE_PIXELS:
        raise ValueError(f"page would exceed {MAX_PAGE_PIXELS:,} pixels at {dpi} DPI")

    pixmap = page.get_pixmap(
        dpi=dpi, colorspace=pymupdf.csRGB, alpha=False, annots=True
    )
    encoded = (
        pixmap.tobytes(output="jpeg", jpg_quality=quality)
        if fmt == "jpeg"
        else pixmap.tobytes()
    )
    relative_path = Path("pages") / f"{page_id}.{_EXTENSIONS[fmt]}"
    target_path = root / relative_path
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    try:
        with NamedTemporaryFile(
            dir=target_path.parent, suffix=".tmp", delete=False
        ) as stream:
            tmp_path = Path(stream.name)
            stream.write(encoded)
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)

    return {
        "image_path": relative_path.as_posix(),
        "image_sha256": hashlib.sha256(encoded).hexdigest(),
        "width_px": pixmap.width,
        "height_px": pixmap.height,
        "width_pt": width_pt,
        "height_pt": height_pt,
        "rotation": page.rotation,
        "bytes": len(encoded),
    }


def parallel_map[Job, Result](
    fn: Callable[[Job], Result], jobs: Iterable[Job], workers: int
) -> Iterator[Result]:
    """Preserve input order while keeping at most one submitted job per worker."""
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    if workers == 1:
        yield from map(fn, jobs)
        return

    source = iter(jobs)
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as executor:
        pending: deque[Future[Result]] = deque()
        try:
            for job in islice(source, workers):
                pending.append(executor.submit(fn, job))
            while pending:
                result = pending.popleft().result()
                for job in islice(source, 1):
                    pending.append(executor.submit(fn, job))
                yield result
        finally:
            for future in pending:
                future.cancel()
