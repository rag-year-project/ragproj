"""Fixed, visually inspected strata. Measurements exclude quality scoring."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter

import psutil
import pymupdf
from PIL import Image, ImageChops, ImageStat

from .render import render_page

SAMPLE = {
    ("MAN-1", 10): "text",
    ("MAN-70", 25): "table",
    ("MAN-1", 18): "wiring",
    ("MAN-70", 3): "illustration",
    ("MAN-54", 4): "scan",
    ("MAN-70", 8): "mixed",
}


def _measure(root: Path, inputs: list, dpi: int, fmt: str) -> dict:
    process = psutil.Process()
    results = []
    for path, number, name in inputs:
        start = perf_counter()
        with pymupdf.open(path) as pdf:
            item = render_page(pdf[number - 1], root, name, dpi, fmt, 92)
        results.append(dict(item, stratum=name, seconds=perf_counter() - start))
    mem = process.memory_info()
    return {
        "dpi": dpi,
        "format": fmt,
        "quality": 92 if fmt == "jpeg" else None,
        "pages": results,
        "seconds": sum(x["seconds"] for x in results),
        "bytes": sum(x["bytes"] for x in results),
        "rss_bytes": getattr(mem, "peak_wset", mem.rss),
        "rss_type": "peak_wset" if hasattr(mem, "peak_wset") else "final_rss",
    }


def pilot(data: Path, pdf_root: Path, root: Path) -> list:
    base = data / "jsons/v2"
    docs = {
        d["doc_id"]: d for d in json.loads((base / "corpus_manifest.json").read_bytes())
    }
    inputs = []
    for (doc, num), name in SAMPLE.items():
        path = pdf_root / docs[doc]["filename"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != docs[doc]["sha256"]:
            raise ValueError(f"PDF mismatch: {path}")
        inputs.append((path, num, name))
    results = []
    for dpi, fmt in [
        (216, "png"),
        (108, "jpeg"),
        (144, "png"),
        (144, "jpeg"),
        (180, "jpeg"),
    ]:
        folder = root / f"{dpi}-{fmt}"
        with ProcessPoolExecutor(1) as pool:
            result = pool.submit(_measure, folder, inputs, dpi, fmt).result()
        for row, (path, num, name) in zip(result["pages"], inputs, strict=True):
            row.update(pdf=path.name, page_num=num)
            with (
                Image.open(root / "216-png" / "pages" / f"{name}.png") as ref,
                Image.open(folder / row["image_path"]) as actual,
            ):
                gray = ref.convert("L")
                mask = gray.point(lambda x: 255 if x < 220 else 0)
                diff = ImageChops.difference(
                    gray,
                    actual.convert("L").resize(gray.size, Image.Resampling.LANCZOS),
                )
                row["ink_mae"] = ImageStat.Stat(diff, mask).mean[0]
        result["ink_mae"] = mean(x["ink_mae"] for x in result["pages"])
        results.append(result)
    (root / "pilot.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf8"
    )
    return results
