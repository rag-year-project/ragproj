"""Prepare structured table evidence and context for page retrieval."""

import argparse
import csv
import io
import json
import os
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pymupdf

from yearproj.corpus_v2 import (
    TOKEN,
    clean,
    corruption,
    load_jsonl,
    severe,
    sha,
    write_json,
)
from yearproj.preprocess_corpus import ROOT
from yearproj.repair_corpus_ocr import write_jsonl

BASE_SHA256 = "ea327511d47c8c72e64887f2888299367293af39da15a9f6f1a17b1ec69c8b73"
OCR_GRID = {("MAN-70", 25), ("MAN-70", 26)}
LABELS = ("Проблема", "Причина", "Устранение")
OCR_FIELDS = (
    "level",
    "page",
    "block",
    "paragraph",
    "line",
    "word",
    "left",
    "top",
    "width",
    "height",
    "confidence",
    "text",
)


def phrase(text):
    return " ".join(clean(text, ()).split())


def ocr_words(page, tessdata):
    from PIL import Image
    from tesserocr import OEM, PSM, PyTessBaseAPI

    pix = page.get_pixmap(dpi=300, colorspace=pymupdf.csRGB, alpha=False)
    raster = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    with PyTessBaseAPI(
        path=str(tessdata), lang="rus+eng", psm=PSM.SPARSE_TEXT, oem=OEM.LSTM_ONLY
    ) as engine:
        engine.SetImage(raster)
        engine.SetSourceResolution(300)
        tsv = engine.GetTSVText(0)
    px_to_pt = 72 / 300
    words = []
    for line in csv.DictReader(
        io.StringIO(tsv), fieldnames=OCR_FIELDS, delimiter="\t", quoting=csv.QUOTE_NONE
    ):
        if line["level"] != "5" or not (line["text"] or "").strip():
            continue
        x, y, w, h = (
            int(line[k]) * px_to_pt for k in ("left", "top", "width", "height")
        )
        words.append((x + w / 2, y + h / 2, h, line["text"], float(line["confidence"])))
    return words


def text_in_cell(words, rect):
    if rect is None:
        return None
    x0, y0, x1, y1 = rect
    words = [item for item in words if x0 <= item[0] < x1 and y0 <= item[1] < y1]
    if not words:
        return ""
    # Group visually adjacent word centers; the OCR block order can cross cell borders.
    lines = []
    for word in sorted(words, key=lambda x: x[1]):
        if not lines or abs(word[1] - lines[-1][0][1]) > max(1.7, 0.40 * word[2]):
            lines.append([word])
        else:
            lines[-1].append(word)
    return "\n".join(" ".join(w[3] for w in sorted(line)) for line in lines)


def grid_is_usable(rows):
    if len(rows) < 3 or len(rows[0]) < 2:
        return False
    populated = [
        sum(bool(value and TOKEN.search(value)) for value in row) for row in rows
    ]
    if populated[0] < 2 or sum(count >= 2 for count in populated) < max(
        3, 0.65 * len(rows)
    ):
        return False
    text = " ".join(value for row in rows for value in row if value)
    return sum(c.isalpha() for c in text) >= 20 and not severe(text, corruption(text))


def normalize_box(box, scale):
    return [round(a / b, 6) for a, b in zip(box, scale, strict=True)]


def spanning_cell(boxes, row_num, col_num):
    """Find the geometric origin of a covered grid position, if unique."""
    header = boxes[0][col_num]
    neighbors = [cell for cell in boxes[row_num] if cell is not None]
    if header is None or not neighbors:
        return None
    low, high = max(c[1] for c in neighbors), min(c[3] for c in neighbors)
    if low >= high:
        return None
    x, y = (header[0] + header[2]) / 2, (low + high) / 2
    matches = [
        [i, j]
        for i, row in enumerate(boxes[: row_num + 1])
        for j, box in enumerate(row)
        if box and box[0] <= x < box[2] and box[1] <= y < box[3]
    ]
    return matches[0] if len(matches) == 1 else None


def encode_grid(rows, boxes, scale, *, resolve_spans=False):
    grid = []
    for i, (row, coords) in enumerate(zip(rows, boxes, strict=True)):
        cells = []
        for j, (value, box) in enumerate(zip(row, coords, strict=True)):
            if box is None:
                origin = spanning_cell(boxes, i, j) if resolve_spans else None
                cells.append({"span_origin": origin} if origin is not None else None)
            else:
                cells.append({"text": value, "bbox": normalize_box(box, scale)})
        grid.append(cells)
    return grid


def structured_tables(job):
    pdf_path, entry, targets, tessdata = job
    doc_id = entry["doc_id"]
    if sha(pdf_path) != entry["sha256"]:
        raise ValueError(f"PDF SHA-256 mismatch: {pdf_path}")
    results, attempts = [], []
    with pymupdf.open(pdf_path) as document:
        if len(document) != entry["pages_count"]:
            raise ValueError(f"PDF page count mismatch: {pdf_path}")
        for page_id, page_num in targets:
            page = document[page_num - 1]
            if page.rotation:
                attempts.append(
                    {"page_id": page_id, "status": "rotation_pending", "tables": 0}
                )
                continue
            tables = page.find_tables(use_layout=False).tables
            visual = (doc_id, page_num) in OCR_GRID
            words = ocr_words(page, tessdata) if visual and tables else ()
            count = 0
            for table_num, table in enumerate(tables, 1):
                if visual and table.col_count != 3:
                    continue
                boxes = [row.cells for row in table.rows]
                if (
                    visual
                    and page_num == 26
                    and all(box is not None for box in boxes[0])
                ):
                    # The repeated header separator is visible on the PDF but missed by the grid detector.
                    separator = page.rect.height * 0.073
                    if all(y0 < separator < y1 for _, y0, _, y1 in boxes[0]):
                        header = [(x0, y0, x1, separator) for x0, y0, x1, _ in boxes[0]]
                        first = [(x0, separator, x1, y1) for x0, _, x1, y1 in boxes[0]]
                        boxes = [header, first, *boxes[1:]]
                rows = (
                    [[text_in_cell(words, box) for box in row] for row in boxes]
                    if visual
                    else table.extract()
                )
                if not grid_is_usable(rows):
                    continue
                labels = list(LABELS) if visual else None
                scale = (page.rect.width, page.rect.height) * 2
                results.append(
                    {
                        "doc_id": doc_id,
                        "page_id": page_id,
                        "page_num": page_num,
                        "table_num": table_num,
                        "bbox": normalize_box(table.bbox, scale),
                        "column_labels": labels,
                        "source": "tesseract_words_on_native_grid"
                        if visual
                        else "pymupdf_grid",
                        "status": "requires_visual_verification",
                        "rows": encode_grid(rows, boxes, scale, resolve_spans=visual),
                    }
                )
                count += 1
            attempts.append(
                {
                    "page_id": page_id,
                    "status": "candidate_grid" if count else "no_eligible_grid",
                    "tables": count,
                }
            )
    return results, attempts


def catalog_key(value):
    return "".join(
        c for c in unicodedata.normalize("NFKC", value).casefold() if c.isalnum()
    )


def searchable_metadata(entry, work):
    """Use manifest values, with evidence-backed category or cover corrections."""
    blocked = work["metadata_status"] == "exclude_review"
    observed = work.get("observed_device_category")
    model = work.get("observed_model_code") if observed else entry["model"]
    aliases = sorted(set(work.get("verified_cover_aliases", []))) if not blocked else []
    return {
        "doc_id": entry["doc_id"],
        "brand": entry["brand"],
        "device_class": entry["macro_category"],
        "category": observed or entry["category"],
        "model": model,
        "verified_aliases": aliases,
        "brand_key": catalog_key(entry["brand"]),
        "model_keys": sorted(
            {catalog_key(value) for value in [model, *aliases] if value}
        ),
        "source_status": work["metadata_status"],
        "usable_as_filter": not blocked,
        "physical_page_count": entry["pages_count"],
    }


def context_text(metadata):
    if not metadata["usable_as_filter"]:
        return ""
    fields = [metadata[key] for key in ("brand", "model", "category")]
    fields.extend(metadata["verified_aliases"])
    return " · ".join(dict.fromkeys(value for value in fields if value))



def contextual_pages(pages, metadata):
    contexts = {row["doc_id"]: context_text(row) for row in metadata}
    for page in pages:
        context = contexts[page["doc_id"]]
        text = page["text"]
        if context and TOKEN.search(text):
            text = context + "\n\n" + text
            yield {**page, "text": text, "char_count": len(text)}
        else:
            yield page


def enrich(args):
    input_path = args.base / "corpus_pages.jsonl"
    if sha(input_path) != BASE_SHA256:
        raise ValueError("This study uses the released v2.0.0 corpus.")
    if args.base.resolve() == args.output.resolve():
        raise ValueError("Write this study to a separate directory.")
    args.output.mkdir(parents=True, exist_ok=True)
    source = load_jsonl(input_path)
    manifest_path = args.base / "corpus_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_doc = {row["doc_id"]: row for row in manifest}
    diagnostics = {
        row["page_id"]: row for row in load_jsonl(args.base / "page_diagnostics.jsonl")
    }
    metadata = {
        row["doc_id"]: row
        for row in json.loads(
            (args.base / "document_metadata.json").read_text(encoding="utf-8")
        )
    }
    filters = [searchable_metadata(row, metadata[row["doc_id"]]) for row in manifest]

    targets = defaultdict(list)
    for row in source:
        pid = row["page_id"]
        doc_id, page_num = row["doc_id"], row["page_num"]
        diag = diagnostics[pid]
        if (doc_id, page_num) in OCR_GRID or (
            diag["table_count_candidate"] and diag["text_source"].startswith("pymupdf")
        ):
            targets[doc_id].append((pid, page_num))
    jobs = [
        (
            args.pdf_dir / by_doc[doc_id]["filename"],
            by_doc[doc_id],
            target,
            args.tessdata,
        )
        for doc_id, target in targets.items()
    ]
    print(
        f"Table grid candidates: {sum(map(len, targets.values()))} pages, {len(jobs)} manuals",
        flush=True,
    )
    proposals, attempts = [], []
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (tables, log) in enumerate(pool.map(structured_tables, jobs), 1):
            proposals.extend(tables)
            attempts.extend(log)
            if i % 10 == 0:
                print(f"Table grid audit {i}/{len(jobs)} manuals", flush=True)
    # Optional text index experiment. Keep source records and the original v2 files intact.
    index_rows = list(contextual_pages(source, filters))

    (args.output / "corpus_manifest.json").write_bytes(manifest_path.read_bytes())
    write_jsonl(args.output / "corpus_pages_contextual.jsonl", index_rows)
    write_jsonl(args.output / "table_evidence.jsonl", proposals)
    write_jsonl(args.output / "table_diagnostics.jsonl", attempts)
    write_json(args.output / "retrieval_metadata.json", filters)
    keys = defaultdict(list)
    for row in filters:
        if row["usable_as_filter"]:
            for key in row["model_keys"]:
                keys[key].append(row["doc_id"])
    write_json(args.output / "model_keys.json", dict(sorted(keys.items())))
    write_json(
        args.output / "summary.json",
        {
            "version": "2.1.0-candidate",
            "base_sha256": BASE_SHA256,
            "documents": len(manifest),
            "physical_pages": len(source),
            "contextualized_pages": sum(
                a["text"] != b["text"] for a, b in zip(source, index_rows, strict=True)
            ),
            "table_attempts": dict(Counter(row["status"] for row in attempts)),
            "table_candidates": dict(Counter(row["source"] for row in proposals)),
            "table_candidate_pages": len({row["page_id"] for row in proposals}),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=ROOT / "data/jsons/v2")
    parser.add_argument("--output", type=Path, default=ROOT / ".tmp/v2_1-rebuild")
    parser.add_argument("--pdf-dir", type=Path, default=ROOT / "data/raw/drive_manuals")
    parser.add_argument("--tessdata", type=Path, default=ROOT / ".tmp/ocr/tessdata")
    parser.add_argument("--workers", type=int, default=6)
    enrich(parser.parse_args())


if __name__ == "__main__":
    main()
