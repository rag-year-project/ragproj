"""Repair empty and visibly damaged extraction in the page-level PDF corpus."""

import argparse
import csv
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from itertools import batched
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile

import pymupdf

from yearproj.preprocess_corpus import ROOT

# PDFs use BEL and backspace for bullets and table-of-contents leaders.
MAPPED_MARKERS = re.compile(r"[\x07\x08]")
BAD_GLYPHS = re.compile(r"[\x00-\x06\x0e-\x1f\x7f-\x84\x86-\x9f\ufffd]|\(cid:\d+\)")
LANGUAGES = {
    "EN": "eng",
    "RU": "rus",
    "FR": "fra",
    "PL": "pol",
    "ZH": "chi_sim",
    "AR": "ara",
    "KK": "kaz",
    "HE": "heb",
    "MS": "msa",
    "DE": "deu",
    "ES": "spa",
}
LANGUAGE_OVERRIDES = {
    ("MAN-27", 45): "chi_sim",
    ("MAN-27", 47): "chi_tra",
    ("MAN-27", 49): "kor",
    ("MAN-27", 51): "tha",
    ("MAN-59", 1): "rus+eng",
    ("MAN-59", 40): "eng",
    ("MAN-83", 455): "eng",
}
GRAY_TEXT_PAGES = {("MAN-1", 8), ("MAN-1", 51), ("MAN-1", 71)}
SPARSE_PAGES = GRAY_TEXT_PAGES | {
    ("MAN-1", 3),
    ("MAN-1", 4),
    ("MAN-1", 5),
    ("MAN-15", 1),
    ("MAN-17", 119),
}
ROTATED_TABLE = ("MAN-17", 119)
COVER_LANGUAGE_TAGS = {("MAN-15", 1): "[en]", ("MAN-59", 1): "[ru]"}
AUDIT_FIELDS = (
    "page_id",
    "doc_id",
    "page_num",
    "issue",
    "action",
    "ocr_language",
    "ocr_psm",
    "ocr_rotation",
    "ocr_binarized",
    "median_word_confidence",
    "chars_before",
    "chars_after",
)


def issue(text: str) -> str:
    if not text.strip():
        return "empty_layer"
    if BAD_GLYPHS.search(text):
        count = len(BAD_GLYPHS.findall(text))
        if count >= 2 and (count / len(text) >= 0.025 or text.count("\ufffd") >= 2):
            return "damaged_layer"
        return "isolated_glyphs"
    if MAPPED_MARKERS.search(text):
        return "layout_markers"
    return ""


def repair_known_encoding(row: dict) -> str:
    text = row["text"]
    if row["doc_id"] == "MAN-74" and 222 <= row["page_num"] <= 234:
        # The Thai font adds a replacement character immediately after sara am.
        return text.replace("\u0e33\ufffd", "\u0e33")
    return text


def ocr_language(entry: dict, page_num: int) -> str:
    override = LANGUAGE_OVERRIDES.get((entry["doc_id"], page_num))
    if override is not None:
        return override
    tags = re.findall(r"\b[A-Z]{2}\b", entry["lang"])
    languages = dict.fromkeys(LANGUAGES[tag] for tag in tags if tag in LANGUAGES)
    return "+".join(languages) or "eng+rus"


def recognize_batch(
    job: tuple[Path, Path, list[tuple[str, int, str, int, int, bool]]],
) -> dict:
    # Each worker owns its PDF and OCR engines. PyMuPDF pages never cross processes.
    from PIL import Image
    from tesserocr import OEM, PyTessBaseAPI

    pdf, tessdata, pages = job
    results = {}
    with pymupdf.open(pdf) as doc, ExitStack() as stack:
        engines = {}
        for page_id, page_num, language, psm, rotation, binarize in pages:
            engine_key = (language, psm)
            if engine_key not in engines:
                engines[engine_key] = stack.enter_context(
                    PyTessBaseAPI(
                        path=str(tessdata),
                        lang=language,
                        psm=psm,
                        oem=OEM.LSTM_ONLY,
                    )
                )
            api = engines[engine_key]
            pixmap = doc[page_num - 1].get_pixmap(
                dpi=250, colorspace=pymupdf.csRGB, alpha=False
            )
            image = Image.frombytes(
                "RGB", (pixmap.width, pixmap.height), pixmap.samples
            )
            if rotation:
                image = image.rotate(rotation, expand=True)
            if binarize:
                # Light gray blocks are otherwise missed during page segmentation.
                image = image.convert("L").point(
                    lambda value: 255 if value >= 140 else 0
                )
            api.SetImage(image)
            api.SetSourceResolution(250)
            try:
                text = api.GetUTF8Text().strip()
                scores = api.AllWordConfidences()
            finally:
                api.Clear()

            confidence = median(scores) if scores else 0
            supported = (
                confidence >= 60
                and sum(score >= 65 for score in scores) >= 2
                and sum(char.isalnum() for char in text) >= 8
                and sum(char.isalpha() for char in text) >= 3
            )
            clean = MAPPED_MARKERS.sub(" ", BAD_GLYPHS.sub(" ", text)).strip()
            results[page_id] = (
                clean if supported else "",
                confidence,
                language,
                psm,
                rotation,
                binarize,
            )
    return results


def write_jsonl(output: Path, pages: list[dict]) -> None:
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=output.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            for page in pages:
                stream.write(json.dumps(page, ensure_ascii=False) + "\n")
            stream.close()
            temporary.replace(output)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)


def repair(
    input_path: Path,
    output: Path,
    audit_path: Path,
    pdf_dir: Path,
    manifest_path: Path,
    tessdata: Path,
    workers: int,
) -> None:
    if audit_path.resolve() in {input_path.resolve(), output.resolve()}:
        raise ValueError(
            "The audit path must differ from the input and output JSONL paths."
        )
    with input_path.open(encoding="utf-8") as source:
        pages = [json.loads(line) for line in source]
    if any("text_source" in row for row in pages):
        raise ValueError(
            "Use the original PyMuPDF JSONL as input to reproduce this repair."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_doc = {row["doc_id"]: row for row in manifest}
    expected = {key: entry["pages_count"] for key, entry in by_doc.items()}
    if Counter(row["doc_id"] for row in pages) != expected:
        raise ValueError("Corpus document IDs or counts do not match the manifest.")
    repaired_encoding = {row["page_id"]: repair_known_encoding(row) for row in pages}
    issues = {
        row["page_id"]: issue(repaired_encoding[row["page_id"]])
        or (
            "encoding_artifact"
            if repaired_encoding[row["page_id"]] != row["text"]
            else ""
        )
        for row in pages
    }
    if len(issues) != len(pages):
        raise ValueError("Duplicate page IDs in the corpus.")
    candidates = defaultdict(list)
    for row in pages:
        if issues[row["page_id"]] in {"empty_layer", "damaged_layer"}:
            entry = by_doc[row["doc_id"]]
            lang = ocr_language(entry, row["page_num"])
            key = row["doc_id"], row["page_num"]
            psm = 11 if key in SPARSE_PAGES else 3
            rotation = 270 if key == ROTATED_TABLE else 0
            candidates[row["doc_id"]].append(
                (
                    row["page_id"],
                    row["page_num"],
                    lang,
                    psm,
                    rotation,
                    key in GRAY_TEXT_PAGES,
                )
            )
    jobs = []
    for doc_id, target_pages in candidates.items():
        entry = by_doc[doc_id]
        pdf = pdf_dir / entry["filename"]
        with pdf.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != entry["sha256"]:
                raise ValueError(f"SHA-256 mismatch: {pdf}")
        jobs.extend((pdf, tessdata, list(batch)) for batch in batched(target_pages, 6))

    models = {
        l
        for targets in candidates.values()
        for _, _, lang, _, _, _ in targets
        for l in lang.split("+")
    }
    missing = sorted(l for l in models if not (tessdata / f"{l}.traineddata").is_file())
    if missing:
        raise ValueError(
            f"Missing Tesseract models in {tessdata}: {', '.join(missing)}"
        )
    print(f"OCR candidates: {sum(map(len, candidates.values()))}", flush=True)
    results = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for index, result in enumerate(pool.map(recognize_batch, jobs), start=1):
            results.update(result)
            if index % 10 == 0 or index == len(jobs):
                print(f"OCR batches finished: {index}/{len(jobs)}", flush=True)

    audit = []
    for row in pages:
        reason = issues[row["page_id"]]
        if not reason:
            continue
        original = row["text"]
        base = repaired_encoding[row["page_id"]]
        text = MAPPED_MARKERS.sub(" ", base).strip()
        recognized, confidence, lang, psm, rotation, binarize = results.get(
            row["page_id"], ("", "", "", "", "", "")
        )
        if recognized:
            text, action = recognized, "ocr_replaced"
            if rotation:
                # The heading above the rotated table is readable in the original layer.
                text = "\n".join([*original.splitlines()[:3], "", text])
            cover_tag = COVER_LANGUAGE_TAGS.get((row["doc_id"], row["page_num"]))
            if cover_tag:
                # Keep the known clean model identifier and title on hybrid covers.
                _, _, tail = original.partition(f"\n{cover_tag}\n")
                extra = dict.fromkeys(
                    line
                    for raw_line in tail.splitlines()
                    if (line := raw_line.strip())
                    and not BAD_GLYPHS.search(line)
                    and line.casefold() not in text.casefold()
                )
                text = "\n".join([text, *extra])
            row["text_source"] = "tesseract"
        elif reason in {"layout_markers", "isolated_glyphs", "encoding_artifact"}:
            text = BAD_GLYPHS.sub(" ", text).strip()
            action = "glyphs_cleaned"
            row["text_source"] = "pymupdf_cleaned"
        else:
            action = "review_required"
            if reason == "damaged_layer":
                # Keep only lines without visible encoding damage for indexing.
                text = "\n".join(
                    line for line in text.split("\n") if not BAD_GLYPHS.search(line)
                ).strip()
                row["text_source"] = "pymupdf_partial"
        row["text"] = text
        row["char_count"] = len(text)
        audit.append(
            {
                **{key: row[key] for key in ("page_id", "doc_id", "page_num")},
                "issue": reason,
                "action": action,
                "ocr_language": lang,
                "ocr_psm": psm,
                "ocr_rotation": rotation,
                "ocr_binarized": binarize,
                "median_word_confidence": confidence,
                "chars_before": len(original),
                "chars_after": len(text),
            }
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(output, pages)
    with audit_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=AUDIT_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(audit)
    print(dict(Counter(row["action"] for row in audit)), flush=True)


def main() -> None:
    corpus = ROOT / "data/jsons/corpus_pages.jsonl"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=corpus)
    parser.add_argument("--output", type=Path, default=corpus)
    parser.add_argument(
        "--audit", type=Path, default=ROOT / "reports/ocr/page_audit.csv"
    )
    parser.add_argument("--pdf-dir", type=Path, default=ROOT / "data/raw/drive_manuals")
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "data/jsons/corpus_manifest.json"
    )
    parser.add_argument("--tessdata", type=Path, default=ROOT / ".tmp/ocr/tessdata")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    repair(
        args.input,
        args.output,
        args.audit,
        args.pdf_dir,
        args.manifest,
        args.tessdata,
        args.workers,
    )


if __name__ == "__main__":
    main()
