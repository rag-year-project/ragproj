"""Evaluate OCR against literal visual transcriptions and check saved full-page text."""

import argparse
import csv
import io
import json
import os
import re
import unicodedata
from collections import Counter, defaultdict
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path

import pymupdf
from PIL import Image

from yearproj.corpus_v2 import clean, load_jsonl, sha, write_json
from yearproj.preprocess_corpus import ROOT

METHODS = (
    "native_clip",
    "tesseract_clip",
    "paddleocr_clip",
    "v1_routed_region",
    "v2_routed_region",
)


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def edits(reference, hypothesis):
    from rapidfuzz.distance import Levenshtein

    r, h = normalize(reference), normalize(hypothesis)
    return {
        "chars": len(r),
        "words": len(r.split()),
        "char_edits": Levenshtein.distance(r, h),
        "word_edits": Levenshtein.distance(r.split(), h.split()),
    }


def render(page, rect=None):
    pix = page.get_pixmap(dpi=250, colorspace=pymupdf.csRGB, alpha=False, clip=rect)
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def build_paddle(language, models):
    from paddleocr import PaddleOCR

    detector = "PP-OCRv5_mobile_det"
    recognizer = f"{'cyrillic' if language == 'ru' else 'en'}_PP-OCRv5_mobile_rec"
    return PaddleOCR(
        text_detection_model_name=detector,
        text_detection_model_dir=str(models / (detector + "_onnx")),
        text_recognition_model_name=recognizer,
        text_recognition_model_dir=str(models / (recognizer + "_onnx")),
        device="cpu",
        engine="onnxruntime",
        engine_config={
            "intra_op_num_threads": 4,
            "inter_op_num_threads": 1,
            "log_severity_level": 3,
        },
        text_det_limit_side_len=1024,
        text_det_limit_type="max",
        text_recognition_batch_size=16,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )


def words_in_region(tsv, resolution, clip):
    width, height = resolution
    x0, y0, x1, y1 = clip
    lines = defaultdict(list)
    fields = (
        None
        if tsv.startswith("level\t")
        else (
            "level",
            "page_num",
            "block_num",
            "par_num",
            "line_num",
            "word_num",
            "left",
            "top",
            "width",
            "height",
            "conf",
            "text",
        )
    )
    for row in csv.DictReader(
        io.StringIO(tsv), fieldnames=fields, delimiter="\t", quoting=csv.QUOTE_NONE
    ):
        if row["level"] != "5" or not (row["text"] or "").strip():
            continue
        x = (int(row["left"]) + int(row["width"]) / 2) / width
        y = (int(row["top"]) + int(row["height"]) / 2) / height
        if x0 <= x <= x1 and y0 <= y <= y1:
            lines[(row["block_num"], row["par_num"], row["line_num"])].append(
                row["text"]
            )
    return "\n".join(" ".join(words) for words in lines.values())


def norm_anchor(text):
    return normalize(text.translate(str.maketrans("–—‑−", "----"))).casefold()


def anchor_present(expected, candidate):
    value = norm_anchor(expected)
    # Word boundaries keep a label such as A16 from matching A160.
    joined = re.sub(r"-[ \t]*\n[ \t]*(?=[^\W\d_])", "", candidate)
    return bool(
        re.search(r"(?<!\w)" + re.escape(value) + r"(?!\w)", norm_anchor(joined))
    )


def evaluate(args):
    import numpy as np
    from tesserocr import OEM, PyTessBaseAPI

    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    baseline = {
        (row["doc_id"], row["page_num"]): row for row in load_jsonl(args.baseline)
    }
    v2_path = args.release / "corpus_pages.jsonl"
    v2 = {(row["doc_id"], row["page_num"]): row for row in load_jsonl(v2_path)}
    audit = {
        row["page_id"]: row
        for row in load_jsonl(args.release / "page_diagnostics.jsonl")
    }
    manifest = {
        row["doc_id"]: row
        for row in json.loads(
            (args.release / "corpus_manifest.json").read_text(encoding="utf-8")
        )
    }
    v1_audit_path = ROOT / "reports/ocr/page_audit.csv"
    with v1_audit_path.open(encoding="utf-8") as stream:
        v1_audit = {row["page_id"]: row for row in csv.DictReader(stream)}
    refs = load_jsonl(args.release / "ocr_reference.jsonl")
    totals, target_totals, independent_totals = (defaultdict(Counter) for _ in range(3))
    details = []
    displayed = {}
    with ExitStack() as stack:
        api, paddle, full = {}, {}, {}

        def tess(lang, mode):
            key = lang, mode
            if key not in api:
                api[key] = stack.enter_context(
                    PyTessBaseAPI(
                        path=str(args.tessdata),
                        lang=lang,
                        psm=mode,
                        oem=OEM.LSTM_ONLY,
                    )
                )
            return api[key]

        def directed_region(
            page,
            key,
            clip,
            native,
            native_sorted,
            row,
            method,
            lang,
            mode,
            rotation=0,
            binarized=False,
        ):
            if method == "tesseract":
                cache = (key, lang, mode, rotation, binarized)
                if cache not in full:
                    image = render(page)
                    if rotation:
                        raise ValueError(
                            f"Region evaluation needs inverse rotation mapping for {key}"
                        )
                    if binarized:
                        image = image.convert("L").point(
                            lambda value: 255 if value >= 140 else 0
                        )
                    engine = tess(lang, mode)
                    engine.SetImage(image)
                    engine.SetSourceResolution(250)
                    full[cache] = (engine.GetTSVText(0), image.size)
                    engine.Clear()
                tsv, size = full[cache]
                return clean(words_in_region(tsv, size, clip), ())
            if method == "pymupdf_layout":
                return clean(native_sorted, ())
            if method == "pymupdf_partial":
                from yearproj.repair_corpus_ocr import BAD_GLYPHS

                return clean(
                    "\n".join(
                        line
                        for line in native.splitlines()
                        if not BAD_GLYPHS.search(line)
                    ),
                    (),
                )
            return (
                clean(native, ())
                if row.get("text_source") or row["text"] != baseline[key]["text"]
                else native
            )

        for i, record in enumerate(refs, 1):
            doc_id, page_num = record["doc_id"], record["page_num"]
            key = doc_id, page_num
            old, new = baseline[key], v2[key]
            doc_path = args.pdf_dir / manifest[doc_id]["filename"]
            if doc_id not in displayed:
                if sha(doc_path) != manifest[doc_id]["sha256"]:
                    raise ValueError(f"Unexpected PDF: {doc_path}")
                displayed[doc_id] = stack.enter_context(pymupdf.open(doc_path))
            page = displayed[doc_id][page_num - 1]
            detail = {
                "fragment_id": i,
                "doc_id": doc_id,
                "page_num": page_num,
                "clip": record["clip"],
                "metric_eligible": record.get("metric_eligible", True),
                "annotation_origin": record.get("annotation_origin", "unknown"),
                "checks": [],
            }
            if detail["metric_eligible"]:
                x0, y0, x1, y1 = record["clip"]
                if not (
                    0 <= x0 < x1 <= 1
                    and 0 <= y0 < y1 <= 1
                    and normalize(record["reference"])
                ):
                    raise ValueError(f"Invalid visual reference region {i}")
                box = pymupdf.Rect(
                    x0 * page.rect.width,
                    y0 * page.rect.height,
                    x1 * page.rect.width,
                    y1 * page.rect.height,
                )
                raw = page.get_text("text", clip=box * page.derotation_matrix).strip()
                sorted_raw = page.get_text(
                    "text", clip=box * page.derotation_matrix, sort=True
                ).strip()
                image = render(page, box)
                language = record.get(
                    "language", "ru" if doc_id in {"MAN-70", "MAN-65"} else "en"
                )
                lang = {"ru": "rus+eng", "en": "eng"}[language]
                engine = tess(lang, 3)
                engine.SetImage(image)
                engine.SetSourceResolution(250)
                tesseract = engine.GetUTF8Text().strip()
                engine.Clear()
                if language not in paddle:
                    paddle[language] = build_paddle(language, args.models)
                bgr = np.asarray(image)[:, :, ::-1].copy()
                paddle_result = "\n".join(
                    text
                    for out in paddle[language].predict(bgr)
                    for text in out["rec_texts"]
                )
                p_audit = v1_audit.get(old["page_id"], {})
                p_lang = p_audit.get("ocr_language") or lang
                p_mode = int(p_audit.get("ocr_psm") or 3)
                p_rotation = int(p_audit.get("ocr_rotation") or 0)
                p_binary = p_audit.get("ocr_binarized") == "True"
                new_audit = audit[new["page_id"]]
                if new_audit["status"] == "ocr_replaced":
                    s_lang, s_mode, s_rotation, s_binary = (
                        new_audit["ocr_language"],
                        3,
                        0,
                        False,
                    )
                else:
                    s_lang, s_mode, s_rotation, s_binary = (
                        p_lang,
                        p_mode,
                        p_rotation,
                        p_binary,
                    )
                old_region = directed_region(
                    page,
                    key,
                    record["clip"],
                    raw,
                    sorted_raw,
                    old,
                    old.get("text_source", "pymupdf"),
                    p_lang,
                    p_mode,
                    p_rotation,
                    p_binary,
                )
                new_region = directed_region(
                    page,
                    key,
                    record["clip"],
                    raw,
                    sorted_raw,
                    new,
                    new_audit["text_source"],
                    s_lang,
                    s_mode,
                    s_rotation,
                    s_binary,
                )
                hypotheses = dict(
                    zip(
                        METHODS,
                        (raw, tesseract, paddle_result, old_region, new_region),
                        strict=True,
                    )
                )
                detail["reference"] = record["reference"]
                detail["predictions"] = hypotheses
                detail["distances"] = {}
                for method, text in hypotheses.items():
                    result = edits(record["reference"], text)
                    totals[method].update(result)
                    if doc_id == "MAN-70":
                        target_totals[method].update(result)
                    if detail["annotation_origin"] == "independent_visual_reader":
                        independent_totals[method].update(result)
                    detail["distances"][method] = result
            for check in record["checks"]:
                items = [
                    part.strip() for part in check["text"].split(";") if part.strip()
                ]
                for expected in items:
                    detail["checks"].append(
                        {
                            "kind": check["kind"],
                            "literal": expected,
                            "v1": anchor_present(expected, old["text"]),
                            "v2": anchor_present(expected, new["text"]),
                        }
                    )
            details.append(detail)
            print(f"Reference {i}/{len(refs)} {doc_id}/{page_num}", flush=True)

    def rates(table):
        return {
            key: {
                **r,
                "cer": r["char_edits"] / r["chars"],
                "wer": r["word_edits"] / r["words"],
            }
            for key, r in table.items()
        }

    anchor_summary = defaultdict(Counter)
    for detail in details:
        for check in detail["checks"]:
            anchor_summary[check["kind"]].update(
                total=1, v1=int(check["v1"]), v2=int(check["v2"])
            )
    write_json(
        args.release / "ocr_evaluation.json",
        {
            "scope": "Literal regional evaluation. Routed estimates project full-page Tesseract words by their centers or re-render native extraction within the clip. Technical anchors are checked against saved full-page corpus text.",
            "reference_sha256": sha(args.release / "ocr_reference.jsonl"),
            "corpus_v2_sha256": sha(v2_path),
            "versions": {
                k: version(k)
                for k in (
                    "pymupdf",
                    "tesserocr",
                    "paddleocr",
                    "onnxruntime",
                    "rapidfuzz",
                )
            },
            "regions": len(details),
            "metric_regions": sum(r["metric_eligible"] for r in details),
            "micro": rates(totals),
            "man70_micro": rates(target_totals),
            "independent_micro": rates(independent_totals),
            "check_totals": {
                mode: sum(r[mode] for r in anchor_summary.values())
                for mode in ("total", "v1", "v2")
            },
            "checks_by_kind": {k: dict(v) for k, v in sorted(anchor_summary.items())},
            "fragments": details,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=ROOT / "data/jsons/v2")
    parser.add_argument(
        "--baseline", type=Path, default=ROOT / "data/jsons/corpus_pages.jsonl"
    )
    parser.add_argument("--pdf-dir", type=Path, default=ROOT / "data/raw/drive_manuals")
    parser.add_argument("--tessdata", type=Path, default=ROOT / ".tmp/ocr/tessdata")
    parser.add_argument("--models", type=Path, default=ROOT / ".tmp/ocr")
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
