"""Validate and fingerprint v2 output and merge separately reviewed metadata."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from yearproj.corpus_v2 import (
    BASE_HASH,
    MANIFEST_HASH,
    VERSION,
    load_jsonl,
    sha,
    write_json,
)
from yearproj.preprocess_corpus import ROOT
from yearproj.repair_corpus_ocr import write_jsonl

# Verified on the rendered images for the 51 pages with no indexed text.
DIAGRAMS = {("MAN-27", 3), ("MAN-46", 25), ("MAN-46", 26)} | {
    ("MAN-42", n) for n in range(17, 24)
}
FORMS = {
    ("MAN-31", 50),
    ("MAN-31", 51),
    ("MAN-44", 19),
    ("MAN-45", 93),
    ("MAN-45", 94),
    ("MAN-45", 95),
    ("MAN-56", 14),
    ("MAN-56", 15),
    ("MAN-57", 23),
    ("MAN-58", 22),
    ("MAN-58", 23),
    ("MAN-61", 34),
    ("MAN-61", 35),
}
BLANK_OR_MARKS = {
    (f"MAN-{doc}", page)
    for doc, pages in {
        1: (76,),
        5: (10,),
        7: (2, 19),
        10: (55,),
        13: (51,),
        15: (23,),
        22: (26,),
        50: (2,),
        59: (2,),
        62: (129, 130, 131),
        70: (7,),
        75: (2, 34),
        76: (42,),
        78: (47, 91),
        79: (19, 26, 27),
        80: (13, 16, 18, 19),
        83: (455,),
        85: (35,),
    }.items()
    for page in pages
}
ANALYSIS_FILES = (
    "corpus_pages.jsonl",
    "corpus_manifest.json",
    "page_diagnostics.jsonl",
    "native_text_changed_pages.jsonl",
    "document_metadata.json",
    "quality_summary.json",
    "ocr_reference.jsonl",
    "ocr_evaluation.json",
    "translation_pilot.jsonl",
    "translation_pilot_report.md",
    "lexical_v1.json",
    "lexical_v2.json",
    "README.md",
)


def finalize(release, baseline):
    baseline_bytes = baseline.read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(baseline_bytes).hexdigest() == BASE_HASH
    old_rows = load_jsonl(baseline)
    corpus = release / "corpus_pages.jsonl"
    new_rows = load_jsonl(corpus)
    audit_path = release / "page_diagnostics.jsonl"
    audit = load_jsonl(audit_path)
    manifest_path = release / "corpus_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    report = json.loads((release / "ocr_evaluation.json").read_text(encoding="utf-8"))
    assert report["corpus_v2_sha256"] == sha(corpus)
    assert report["reference_sha256"] == sha(release / "ocr_reference.jsonl")
    assert sha(manifest_path) == MANIFEST_HASH
    assert len(manifest) == 85 and len(old_rows) == len(new_rows) == len(audit) == 5022
    assert Counter(row["doc_id"] for row in new_rows) == {
        doc["doc_id"]: doc["pages_count"] for doc in manifest
    }
    assert len({row["page_id"] for row in new_rows}) == len(new_rows)
    by_id = {}
    for before, after, diagnosis in zip(old_rows, new_rows, audit, strict=True):
        assert set(before) == set(after)
        for key in before.keys() - {"text", "char_count", "text_source"}:
            assert before[key] == after[key]
        for key in ("doc_id", "page_id", "page_num"):
            assert after[key] == diagnosis[key]
        assert after["char_count"] == len(after["text"])
        by_id[after["page_id"]] = after

    translated = {}
    for record in load_jsonl(release / "translation_pilot.jsonl"):
        page = by_id[record["page_id"]]
        for key in ("doc_id", "page_num", "page_id"):
            assert record[key] == page[key]
        assert record["text_original"] == page["text"]
        assert (
            hashlib.sha256(page["text"].encode()).hexdigest()
            == record["source_text_sha256"]
        )
        assert (
            record["translation_status"] == "translated" and record["text_ru"].strip()
        )
        translated[record["page_id"]] = record
    assert len(translated) == 8

    empty_review = Counter()
    assert {
        (row["doc_id"], row["page_num"]) for row in audit if not row["indexable_after"]
    } == DIAGRAMS | FORMS | BLANK_OR_MARKS
    for row in audit:
        row["translation_status"] = (
            "pilot_requires_review"
            if row["page_id"] in translated
            else "not_translated"
        )
        if not row["indexable_after"]:
            key = row["doc_id"], row["page_num"]
            label = (
                "diagram_with_visual_labels"
                if key in DIAGRAMS
                else "lined_notes_form"
                if key in FORMS
                else "blank_or_print_marks_only"
            )
            row["visual_review"] = label
            empty_review[label] += 1
        else:
            row["visual_review"] = "not_individually_classified"
    assert sum(empty_review.values()) == 51

    doc_path = release / "document_metadata.json"
    docs = json.loads(doc_path.read_text(encoding="utf-8"))
    translations_by_doc = Counter(record["doc_id"] for record in translated.values())
    russian_models = {}
    for doc in docs:
        key = tuple(
            re.sub(r"[^\w]+", "", doc[field].casefold()) for field in ("brand", "model")
        )
        if all(key) and doc["russian_page_candidates"]:
            russian_models.setdefault(key, []).append(doc["doc_id"])
    for doc in docs:
        key = tuple(
            re.sub(r"[^\w]+", "", doc[field].casefold()) for field in ("brand", "model")
        )
        doc["same_model_russian_candidates"] = [
            match for match in russian_models.get(key, []) if match != doc["doc_id"]
        ]
        doc["translation_status"] = (
            "partial_pilot_requires_review"
            if translations_by_doc[doc["doc_id"]]
            else "not_translated"
        )
        doc["translated_pages"] = translations_by_doc[doc["doc_id"]]
        if doc["doc_id"] == "MAN-70":
            doc["verified_cover_aliases"] = [
                "ECAM22X.6Y",
                "22X.8Y",
                "Magnifica Start",
            ]
            doc["verified_cover_page"] = 1
            doc["inferred_cover_aliases"] = ["ECAM22X.8Y"]
        elif doc["doc_id"] == "MAN-15":
            doc["observed_device_category"] = "Варочная панель"
            doc["observed_model_code"] = "PIE...B..."
            doc["metadata_evidence_page"] = 1
        elif doc["doc_id"] == "MAN-83":
            doc["russian_equivalence_status"] = "parallel_section_visually_verified"
            doc["russian_equivalence_examples"] = [
                {
                    "en_page": 23,
                    "ru_page": 383,
                    "evidence": "BONECO U350 manual section cover",
                },
                {
                    "en_page": 24,
                    "ru_page": 384,
                    "evidence": "Equivalent contents sections",
                },
            ]

    baseline_result = json.loads(
        (release / "lexical_v1.json").read_text(encoding="utf-8")
    )
    release_result = json.loads(
        (release / "lexical_v2.json").read_text(encoding="utf-8")
    )
    assert baseline_result["hashes"]["pages"] == BASE_HASH
    assert release_result["hashes"]["pages"] == sha(corpus)
    assert all(
        baseline_result["hashes"][key] == release_result["hashes"][key]
        for key in ("manifest", "benchmark", "primary")
    )
    assert baseline_result["code_revision"] == release_result["code_revision"]
    assert baseline_result["top_k"] == release_result["top_k"] == 10
    for name in baseline_result["models"]:
        assert (
            baseline_result["models"][name]["parameters"]
            == release_result["models"][name]["parameters"]
        )

    write_jsonl(audit_path, audit)
    write_json(doc_path, docs)
    write_json(
        release / "release.json",
        {
            "version": VERSION,
            "base_snapshot_sha256": BASE_HASH,
            "documents": len(docs),
            "physical_pages": len(audit),
            "visual_review_nonindexable": dict(empty_review),
            "metadata_completeness": {
                name: sum(bool(doc[name]) for doc in docs)
                for name in (
                    "brand",
                    "model",
                    "device_category",
                    "device_class",
                    "source_url",
                    "model_alias_candidates",
                    "outline",
                )
            },
            "translation_pilot_pages": len(translated),
            "compatible_page_schema": True,
        },
    )
    files = sorted((*ANALYSIS_FILES, "release.json"))
    (release / "SHA256SUMS").write_text(
        "".join(f"{sha(release / name)}  {name}\n" for name in files),
        encoding="utf-8",
        newline="\n",
    )
    print(f"v{VERSION}: {len(new_rows)} pages, {len(files)} SHA-256 checksums")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=ROOT / "data/jsons/v2")
    parser.add_argument(
        "--baseline", type=Path, default=ROOT / "data/jsons/corpus_pages.jsonl"
    )
    args = parser.parse_args()
    finalize(args.release, args.baseline)


if __name__ == "__main__":
    main()
