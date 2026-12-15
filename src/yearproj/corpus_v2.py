"""Build the separate, page-compatible second release of the PDF corpus."""

import argparse
import csv
import hashlib
import json
import os
import re
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from itertools import batched, pairwise
from pathlib import Path
from statistics import median

import pymupdf
from langdetect import DetectorFactory, LangDetectException, detect_langs

from yearproj.preprocess_corpus import ROOT
from yearproj.repair_corpus_ocr import (
    BAD_GLYPHS,
    MAPPED_MARKERS,
    ocr_language,
    recognize_batch,
    write_jsonl,
)

BASE_REVISION = "dfbb7cbde06b3d43cf35233b0660d0ce8f858c7f"
BASE_HASH = "4b8a81a6bad0a93d8df4f19a2f798bca24b35739f57f8f670183f8bd2c9812d1"
MANIFEST_HASH = "892cc1a2048b1366c47ec7bae88f0c1913fecaf065f8026c443ee68f980e0d15"
VERSION = "2.0.0"
DetectorFactory.seed = 42
CYR = re.compile(r"[А-Яа-яЁё\u0400-\u04ff]")
LAT = re.compile(r"[A-Za-z]")
WORD = re.compile(r"[^\W_]{4,}")
FOLD_WORD = re.compile(r"\b([^\W\d_]{3,})-[ \t]*\n[ \t]*([^\W\d_]{2,})\b")
TERM = re.compile(
    r"\b(?:[A-ZА-Я]{1,6}\d[\w.-]*|\d+(?:[.,]\d+)?\s?(?:°[CFС]|Hz|kW|V|mm|ml|bar|мл|мм|Гц|кВт|В)\b)"
)
DOWNLOAD_FOOTER = re.compile(
    r"(?im)^[ \t]*downloaded from www\.manualslib\.com manuals search engine[ \t]*$"
)
MODEL = re.compile(
    r"(?i)\b(?:ECAM|EXAM|EN|ETAM|ESAM|ECP|EC|PUH|RF|RS|NN|KX)[ -]?\d[\w.+-]{1,24}"
)
TOKEN = re.compile(r"\w+")


def load_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def corruption(text):
    words = WORD.findall(text)
    mixed = sum(bool(CYR.search(word) and LAT.search(word)) for word in words)
    # Require lowercase Cyrillic when digits mix with letters. Normal A16/ECAM codes are unaffected.
    digits = sum(
        bool(re.search(r"[а-яё]", word) and re.search(r"\d", word)) for word in words
    )
    broken = sum(
        bool(
            (CYR.search(word) and LAT.search(word))
            or (re.search(r"[а-яё]", word) and re.search(r"\d", word))
        )
        for word in words
    )
    glyphs = len(BAD_GLYPHS.findall(text)) + sum(
        "\ue000" <= char <= "\uf8ff" for char in text
    )
    return {
        "long_tokens": len(words),
        "mixed_script_tokens": mixed,
        "cyrillic_digit_tokens": digits,
        "broken_tokens": broken,
        "bad_glyphs": glyphs,
    }


def severe(text, stats):
    return (
        stats["long_tokens"] >= 8
        and stats["broken_tokens"] >= 5
        and stats["broken_tokens"] / stats["long_tokens"] >= 0.14
    ) or (stats["bad_glyphs"] >= 5 and stats["bad_glyphs"] / max(1, len(text)) >= 0.025)


def inspect_document(job):
    pdf, entry = job
    if sha(pdf) != entry["sha256"]:
        raise ValueError(f"PDF SHA-256 mismatch: {pdf}")
    rows = []
    with pymupdf.open(pdf) as doc:
        if len(doc) != entry["pages_count"]:
            raise ValueError(f"PDF page count mismatch: {pdf}")
        outline = [
            [depth, title, page]
            for depth, title, page in doc.get_toc()
            if 1 <= page <= len(doc)
        ]
        for page_num, page in enumerate(doc, 1):
            flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
            dictionary = page.get_text("dict", flags=flags)
            raw = page.get_text("text").strip()
            pix = page.get_pixmap(
                matrix=pymupdf.Matrix(0.28, 0.28),
                colorspace=pymupdf.csGRAY,
                alpha=False,
            )
            hist = Counter(pix.samples)
            count = pix.width * pix.height
            common, _ = hist.most_common(1)[0]
            uniform = (
                sum(n for tone, n in hist.items() if abs(tone - common) <= 5) / count
            )
            blocks, sizes, heads = [], [], []
            for block in dictionary["blocks"]:
                if block["type"] != 0:
                    continue
                lines = []
                for line in block["lines"]:
                    spans = line["spans"]
                    value = "".join(span["text"] for span in spans).strip()
                    if not value:
                        continue
                    size = max(span["size"] for span in spans)
                    sizes.extend(
                        span["size"] for span in spans if len(span["text"].strip()) >= 8
                    )
                    lines.append(value)
                    heads.append((value, size, line["bbox"][1]))
                if lines:
                    blocks.append((block["bbox"], "\n".join(lines)))
            body_size = median(sizes) if sizes else 0
            headings = [
                value
                for value, size, y in heads
                if body_size
                and size >= 1.24 * body_size
                and 5 <= len(value) <= 130
                and page.rect.height * 0.025 <= y <= page.rect.height * 0.9
                and not severe(value, corruption(value))
                and not BAD_GLYPHS.search(value)
            ][:8]
            margins = [
                value
                for value, _, y in heads
                if (y < page.rect.height * 0.06 or y > page.rect.height * 0.91)
                and sum(letter.isalpha() for letter in value) >= 5
            ]
            major = [box for box, value in blocks if len(value) >= 35]
            w = page.rect.width
            left = [box for box in major if box[0] < 0.25 * w and box[2] < 0.60 * w]
            right = [box for box in major if box[0] > 0.43 * w and box[2] > 0.70 * w]
            columns = any(
                min(a[3], b[3]) - max(a[1], b[1]) > 12 and a[2] + 5 < b[0]
                for a in left
                for b in right
            )
            order = any(a[1] > b[1] + 28 for a, b in pairwise(major))
            sorted_text = (
                "\n\n".join(
                    value
                    for _, value in sorted(blocks, key=lambda x: (x[0][1], x[0][0]))
                )
                if order and not columns and page.rotation == 0
                else ""
            )
            rows.append(
                {
                    "page_num": page_num,
                    "raw": raw,
                    "visual_uniformity": round(uniform, 6),
                    "raster_blank_candidate": uniform >= 0.9997
                    and len(TOKEN.findall(raw)) <= 2,
                    "columns_candidate": columns,
                    "reading_order_candidate": order or columns,
                    "sorted_text": sorted_text,
                    "headings": headings,
                    "margins": margins,
                }
            )
    return entry["doc_id"], rows, outline


def clean(text, witnesses):
    text = unicodedata.normalize("NFC", text)
    text = MAPPED_MARKERS.sub(" ", BAD_GLYPHS.sub(" ", text))
    text = text.replace("\u00ad\n", "").replace("\u00ad", "")
    text = DOWNLOAD_FOOTER.sub("", text)
    return FOLD_WORD.sub(
        lambda m: (
            "".join(m.groups()) if "".join(m.groups()).casefold() in witnesses else m[0]
        ),
        text,
    ).strip()


def language(text, stats):
    letters = [c for c in text if c.isalpha()]
    if len(letters) < 20 or severe(text, stats):
        return "unknown", [], 0.0
    script_patterns = {
        "cyrillic": CYR,
        "latin": LAT,
        "arabic": re.compile(r"[\u0600-\u06ff]"),
        "cjk": re.compile(r"[\u3400-\u9fff\u3040-\u30ff]"),
        "hangul": re.compile(r"[\uac00-\ud7af]"),
        "thai": re.compile(r"[\u0e00-\u0e7f]"),
        "hebrew": re.compile(r"[\u0590-\u05ff]"),
        "greek": re.compile(r"[\u0370-\u03ff]"),
    }
    script_counts = {
        k: sum(bool(v.fullmatch(c)) for c in letters)
        for k, v in script_patterns.items()
    }
    scripts = [
        k for k, v in script_counts.items() if v >= 18 and v / len(letters) >= 0.16
    ]
    sample = " ".join(text.split())
    if len(sample) > 1600:
        sample = (
            sample[:650]
            + " "
            + sample[len(sample) // 2 : len(sample) // 2 + 350]
            + " "
            + sample[-600:]
        )
    try:
        # Page-level classification plus independent language evidence in substantive blocks.
        guesses = detect_langs(sample)
        top = guesses[0]
        codes = {top.lang} if top.prob >= 0.65 else set()
        paragraphs = [
            block for block in re.split(r"\n[ \t]*\n", text) if len(block) >= 160
        ]
        if len(paragraphs) >= 2:
            evidence = Counter()
            for block in [*paragraphs[:3], *paragraphs[3:][-3:]]:
                if sum(c.isalpha() for c in block) >= 100:
                    block_guess = detect_langs(block[:550])[0]
                    if block_guess.prob >= 0.96:
                        evidence[block_guess.lang] += 1
            codes.update(code for code, count in evidence.items() if count >= 2)
        return (
            "mixed"
            if len(scripts) >= 2 or len(codes) >= 2
            else top.lang
            if top.lang in codes
            else "unknown",
            sorted(codes),
            round(top.prob, 4),
        )
    except LangDetectException:
        return "unknown", [], 0.0


def language_job(job):
    page_id, text, stats = job
    return page_id, language(text, stats)


def match_blank(state, raw, current):
    return (
        state["raster_blank_candidate"]
        and len(TOKEN.findall(raw)) <= 2
        and len(TOKEN.findall(current)) <= 2
    )


def build(args):
    input_hash = sha(args.baseline)
    # Accept a Git CRLF checkout by hashing the LF-normalized original bytes.
    normalized_hash = hashlib.sha256(
        args.baseline.read_bytes().replace(b"\r\n", b"\n")
    ).hexdigest()
    if BASE_HASH not in (input_hash, normalized_hash):
        raise ValueError("Unexpected baseline corpus. Use the dfbb7cb snapshot.")
    manifest_bytes = args.manifest.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(manifest_bytes).hexdigest() != MANIFEST_HASH:
        raise ValueError("Unexpected manifest. Use the one paired with dfbb7cb.")
    baseline = load_jsonl(args.baseline)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    by_doc = {row["doc_id"]: row for row in manifest}
    with args.eda.open(encoding="utf-8") as stream:
        eda = {row["page_id"]: row for row in csv.DictReader(stream)}
    if len(baseline) != sum(row["pages_count"] for row in manifest) or set(eda) != {
        row["page_id"] for row in baseline
    }:
        raise ValueError("Mismatched corpus, EDA, or manifest.")
    jobs = [(args.pdf_dir / row["filename"], row) for row in manifest]
    geometry, outlines = {}, {}
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (doc_id, rows, outline) in enumerate(
            pool.map(inspect_document, jobs), 1
        ):
            geometry.update({(doc_id, row["page_num"]): row for row in rows})
            outlines[doc_id] = outline
            if i % 15 == 0:
                print(f"PDF audit: {i}/{len(manifest)}", flush=True)

        groups, profiles = defaultdict(list), {}
        for row in baseline:
            key = row["doc_id"], row["page_num"]
            stats = corruption(row["text"])
            state = geometry[key]
            broken = severe(row["text"], stats)
            blank = match_blank(state, state["raw"], row["text"])
            candidate = (
                "damaged"
                if broken
                else "empty_visible"
                if not TOKEN.search(row["text"]) and not blank
                else ""
            )
            profiles[row["page_id"]] = (stats, candidate)
            if candidate:
                lang = ocr_language(by_doc[key[0]], key[1])
                if key[0] == "MAN-70":
                    lang = "rus+eng"
                elif key == ("MAN-27", 30):
                    lang = "ell+eng"
                groups[key[0]].append((row["page_id"], key[1], lang, 3, 0, False))
        ocr_jobs = [
            (args.pdf_dir / by_doc[doc]["filename"], args.tessdata, list(batch))
            for doc, pages in groups.items()
            for batch in batched(pages, 5)
        ]
        for targets in groups.values():
            for _, _, models, *_ in targets:
                for model in models.split("+"):
                    if not (args.tessdata / f"{model}.traineddata").is_file():
                        raise ValueError(f"Missing Tesseract model {model}")
        print(
            f"OCR candidates: {sum(map(len, groups.values()))}; documents: {len(groups)}",
            flush=True,
        )
        ocr = {}
        for result in pool.map(recognize_batch, ocr_jobs):
            ocr.update(result)

        words, margins = defaultdict(Counter), defaultdict(Counter)
        for row in baseline:
            key = row["doc_id"], row["page_num"]
            if not profiles[row["page_id"]][1]:
                words[key[0]].update(
                    word.casefold() for word in WORD.findall(row["text"])
                )
            margins[key[0]].update(set(geometry[key]["margins"]))
        native_witnesses = {
            k: {w for w, n in counts.items() if n >= 2} for k, counts in words.items()
        }
        for doc_id, targets in groups.items():
            for page_id, *_ in targets:
                words[doc_id].update(
                    word.casefold() for word in WORD.findall(ocr[page_id][0])
                )
        ocr_witnesses = {
            k: {w for w, n in counts.items() if n >= 2} for k, counts in words.items()
        }

        pages, audit, originals = [], [], []
        for original in baseline:
            row = original.copy()
            doc_id, page_num, page_id, old = (
                row[k] for k in ("doc_id", "page_num", "page_id", "text")
            )
            state = geometry[doc_id, page_num]
            raw = state["raw"]
            stats, candidate = profiles[page_id]
            table_count = int(eda[page_id]["table_count_candidate"])
            blank = match_blank(state, raw, old)
            selected, status = old, "existing"
            method = row.get("text_source", "pymupdf")
            rec, conf, lang, *_ = ocr.get(page_id, ("", None, ""))
            flags = []
            technical_before = set(TERM.findall(old))
            if candidate:
                flags.append(candidate)
                # Confidence is an eligibility check, while script damage and coverage govern replacement.
                if (
                    rec
                    and not severe(rec, corruption(rec))
                    and (
                        candidate == "empty_visible"
                        # The rendered cover has one Russian title. Its PDF layer
                        # includes strings in several languages absent from the image.
                        or ((doc_id, page_num) == ("MAN-70", 1) and "ECAM22X.6Y" in rec)
                        or sum(c.isalnum() for c in rec)
                        >= 0.44 * sum(c.isalnum() for c in old)
                    )
                ):
                    selected, status, method = rec, "ocr_replaced", "tesseract"
                else:
                    status = "review_required"
            elif (
                method == "pymupdf"
                and not table_count
                and state["sorted_text"]
                and Counter(TOKEN.findall(raw))
                == Counter(TOKEN.findall(state["sorted_text"]))
                and Counter(TOKEN.findall(raw)) == Counter(TOKEN.findall(old))
            ):
                selected, status, method = (
                    state["sorted_text"],
                    "reordered_blocks",
                    "pymupdf_layout",
                )
            witnesses = ocr_witnesses if status == "ocr_replaced" else native_witnesses
            text = clean(selected, witnesses.get(doc_id, ()))
            if text != selected and status == "existing":
                status = "cleaned"
            row["text"] = text
            row["char_count"] = len(text)
            # Original per-row key set is kept. The audit is authoritative for new provenance.
            if "text_source" in row and method == "tesseract":
                row["text_source"] = method
            after = corruption(text)
            if blank:
                flags.append("physical_blank_candidate")
            if not raw:
                flags.append("no_native_text_layer")
                if not blank and TOKEN.search(text):
                    flags.append("readable_without_native_layer")
                elif not blank:
                    flags.append("visual_content_without_verified_text")
            if corruption(raw)["bad_glyphs"]:
                flags.append("native_encoding_damage_candidate")
            if stats["bad_glyphs"] or MAPPED_MARKERS.search(old):
                flags.append("old_invalid_glyphs")
            if FOLD_WORD.search(old) or "\u00ad" in old:
                flags.append("line_hyphen_candidate")
            if state["reading_order_candidate"]:
                flags.append("reading_order_candidate")
            if table_count:
                flags.append("table_structure_candidate")
            repeated = [
                v
                for v in state["margins"]
                if margins[doc_id][v] >= max(4, by_doc[doc_id]["pages_count"] * 0.35)
            ]
            if repeated or DOWNLOAD_FOOTER.search(old):
                flags.append("repeated_margin_candidate")
            technical_lost = sorted(technical_before - set(TERM.findall(text)))
            if technical_lost:
                flags.append("technical_token_difference")
            audit.append(
                {
                    "doc_id": doc_id,
                    "page_id": page_id,
                    "page_num": page_num,
                    "status": status,
                    "text_source": method,
                    "ocr_language": lang,
                    "ocr_median_word_confidence": conf,
                    "flags": sorted(flags),
                    "before": stats,
                    "after": after,
                    "severe_before": severe(old, stats),
                    "severe_after": severe(text, after),
                    "nonspace_before": sum(not c.isspace() for c in old),
                    "nonspace_after": sum(not c.isspace() for c in text),
                    "indexable_before": bool(TOKEN.search(old)),
                    "indexable_after": bool(TOKEN.search(text)),
                    "physical_blank_candidate": blank,
                    "visual_uniformity": state["visual_uniformity"],
                    "table_count_candidate": table_count,
                    "table_detection_status": eda[page_id]["table_detection_status"],
                    "technical_difference_candidates": technical_lost[:30],
                    "repeated_margins": sorted(set(repeated))[:12],
                    "headings_candidates": state["headings"]
                    if not candidate
                    else [
                        line
                        for line in text.splitlines()
                        if 8 <= len(line) <= 120
                        and re.match(r"^\d+(?:\.\d+)*\.?\s+[А-ЯA-Z]", line)
                    ][:8],
                }
            )
            if text != old or candidate or raw != old:
                originals.append(
                    {
                        "page_id": page_id,
                        "doc_id": doc_id,
                        "page_num": page_num,
                        "native_text": raw,
                    }
                )
            pages.append(row)

        print("Analyzing page languages", flush=True)
        language_inputs = [
            (row["page_id"], row["text"], a["after"])
            for row, a in zip(pages, audit, strict=True)
        ]
        for record, (pid, (label, codes, certainty)) in zip(
            audit, pool.map(language_job, language_inputs, chunksize=40), strict=True
        ):
            assert record["page_id"] == pid
            record.update(
                language=label, language_codes=codes, language_confidence=certainty
            )

    save(args, manifest, pages, audit, originals, outlines, input_hash, manifest_bytes)


def save(args, manifest, pages, audit, originals, outlines, input_hash, manifest_bytes):
    args.output.mkdir(parents=True, exist_ok=True)
    by_doc = defaultdict(list)
    for record in audit:
        by_doc[record["doc_id"]].append(record)
    documents = []
    for entry in manifest:
        records = by_doc[entry["doc_id"]]
        counts = Counter(record["language"] for record in records)
        evidence = Counter(
            code for record in records for code in record["language_codes"]
        )
        substantive = sorted(code for code, n in evidence.items() if n >= 2)
        doc_type = (
            "multilingual"
            if len(substantive) > 1
            else (
                {"en": "english", "ru": "russian"}.get(substantive[0], "other")
                if substantive
                else "undetermined"
            )
        )
        model_codes = set(MODEL.findall(entry["model"]))
        for _, name, _ in outlines[entry["doc_id"]]:
            model_codes.update(MODEL.findall(name))
        documents.append(
            {
                "doc_id": entry["doc_id"],
                "filename": entry["filename"],
                "device_category": entry["category"],
                "device_class": entry["macro_category"],
                "brand": entry["brand"],
                "model": entry["model"],
                "model_alias_candidates": sorted(model_codes),
                "family_evidence": "manual_model_field_and_bookmarks",
                "source_url": entry["source_url"],
                "source_sha256": entry["sha256"],
                "metadata_status": {
                    "MAN-15": "source_category_conflict",
                    "MAN-19": "exclude_review",
                }.get(entry["doc_id"], "manifest_not_independently_verified"),
                "language_declared": entry["lang"],
                "language_type_candidate": doc_type,
                "page_language_counts": dict(counts),
                "languages_with_evidence": substantive,
                "russian_page_candidates": [
                    r["page_num"]
                    for r in records
                    if r["language"] == "ru" or "ru" in r["language_codes"]
                ],
                "russian_equivalence_status": "possible_russian_section_needs_alignment"
                if "ru" in substantive and len(substantive) > 1
                else (
                    "russian_pages_present"
                    if "ru" in substantive
                    else "not_detected_within_document"
                ),
                "ocr_status_counts": dict(Counter(r["status"] for r in records)),
                "translation_status": "original_corpus",
                "outline": outlines[entry["doc_id"]],
            }
        )
    output = args.output
    write_jsonl(output / "corpus_pages.jsonl", pages)
    # Byte-for-byte manifest compatibility with the current lexical loader.
    (output / "corpus_manifest.json").write_bytes(manifest_bytes)
    write_jsonl(output / "page_diagnostics.jsonl", audit)
    write_jsonl(output / "native_text_changed_pages.jsonl", originals)
    write_json(output / "document_metadata.json", documents)
    summary = {
        "version": VERSION,
        "base_revision": BASE_REVISION,
        "baseline_file_sha256": input_hash,
        "documents": len(manifest),
        "pages": len(pages),
        "status": dict(Counter(r["status"] for r in audit)),
        "flags": dict(Counter(flag for r in audit for flag in r["flags"])),
        "language_pages": dict(Counter(r["language"] for r in audit)),
        "language_documents": dict(
            Counter(r["language_type_candidate"] for r in documents)
        ),
        "severe_before": sum(r["severe_before"] for r in audit),
        "severe_after": sum(r["severe_after"] for r in audit),
        "indexed_before": sum(r["indexable_before"] for r in audit),
        "indexed_after": sum(r["indexable_after"] for r in audit),
        "man70": [r for r in audit if r["doc_id"] == "MAN-70"],
        "versions": {
            key: version(key)
            for key in ("pymupdf", "tesserocr", "langdetect", "pillow")
        },
        "tessdata_sha256": {
            path.stem: sha(path) for path in sorted(args.tessdata.glob("*.traineddata"))
        },
    }
    write_json(output / "quality_summary.json", summary)
    print(
        {k: v for k, v in summary.items() if k not in {"man70", "tessdata_sha256"}},
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline", type=Path, default=ROOT / "data/jsons/corpus_pages.jsonl"
    )
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "data/jsons/corpus_manifest.json"
    )
    parser.add_argument("--eda", type=Path, default=ROOT / "reports/eda/pages.csv")
    parser.add_argument("--pdf-dir", type=Path, default=ROOT / "data/raw/drive_manuals")
    parser.add_argument("--tessdata", type=Path, default=ROOT / ".tmp/ocr/tessdata")
    parser.add_argument("--output", type=Path, default=ROOT / "data/jsons/v2")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.output.resolve() in {
        args.baseline.resolve().parent,
        args.manifest.resolve().parent,
    }:
        parser.error("Use a separate output directory for v2.")
    build(args)


if __name__ == "__main__":
    main()
