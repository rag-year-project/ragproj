"""Build the separate v2.2 document-level metadata release."""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from yearproj.corpus.manual_features import LEADER, extract_features
from yearproj.corpus.manual_model_index import build_model_index
from yearproj.corpus.manual_sections import (
    HEADING_CUES,
    SECTION_NUMBER,
    extract_sections,
)
from yearproj.corpus_v2 import load_jsonl, sha, write_json
from yearproj.preprocess_corpus import ROOT
from yearproj.repair_corpus_ocr import write_jsonl

VERSION = "2.2.0"
DATA = ROOT / "data" / "jsons"
INPUTS = (
    "v2/corpus_pages.jsonl",
    "v2/page_diagnostics.jsonl",
    "v2/document_metadata.json",
    "v2_1/retrieval_metadata.json",
)
PROCEDURE = re.compile(
    r"\b(?:первое включение|подготовк\w*|использовани\w*|запуск\w*|эксплуатаци\w*|"
    r"приготовлени\w*|очист\w*|уход\w*|обслуживани\w*|удаление накипи|"
    r"first use|getting started|using|prepar\w*|cook\w*|clean\w*|maintenance|"
    r"descal\w*|replac\w*)\b",
    re.IGNORECASE,
)
VISUAL_CHECKS = {
    ("MAN-22", "technical_specification", "мощность", 7): "Мощность 860 Вт",
    ("MAN-22", "program_or_mode", "жарка", 7): "7. ЖАРКА",
    ("MAN-60", "program_or_mode", "convection", 6): "3D hot air",
    ("MAN-60", "program_or_mode", "pizza", 6): "Pizza setting",
    ("MAN-70", "component", "removable_brew_unit", 5): "A6. Выдвижной заварочный узел",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprint_inputs():
    expected = {}
    for folder in ("v2", "v2_1"):
        for line in (
            (DATA / folder / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
        ):
            checksum, name = line.split(maxsplit=1)
            expected[f"{folder}/{name}"] = checksum
    checksums = {name: sha(DATA / name) for name in INPUTS}
    if any(expected[name] != value for name, value in checksums.items()):
        raise ValueError("A v2/v2.1 input differs from its release checksum")
    return checksums


def section_selection(sections, diagnostics):
    """Pick the titles used in the lexical profile, retaining their citations."""
    by_kind = defaultdict(list)
    for entry in sections:
        language = diagnostics[entry["page_id"]]["language"]
        if language in {"ru", "en", "mixed", "unknown"}:
            by_kind[entry["kind"]].append(entry)
    seen = set()
    selected = []
    procedures = []
    for kind in ("table_of_contents", "pdf_outline", "page_heading"):
        for entry in by_kind[kind]:
            title = SECTION_NUMBER.sub("", entry["title"]).strip()
            if (
                not title[:1].isupper()
                or not HEADING_CUES.search(title)
                or title.casefold() in seen
            ):
                continue
            seen.add(title.casefold())
            if PROCEDURE.search(title):
                procedures.append(entry)
            else:
                selected.append(entry)
    return selected[:12], procedures[:10]


def compact(fragments):
    """Remove display whitespace and repeated fragments from the index text only."""
    unique = {}
    for fragment in fragments:
        normalized = " ".join(LEADER.sub(" ", fragment).split())
        if normalized:
            unique.setdefault(normalized.casefold(), normalized)
    return list(unique.values())


def profile_for(row, document, pages, diagnostics):
    doc_id = row["doc_id"]
    eligible = row["usable_as_filter"]
    sections = []
    features = {}
    if eligible:
        sections = extract_sections(
            pages, outline=document["outline"], diagnostics=diagnostics
        )
        features = extract_features(pages, diagnostics, row["category"])
    for kind, items in features.items():
        for item in items:
            check = (doc_id, kind, item["key"], item["page_num"])
            if check in VISUAL_CHECKS:
                item["status"] = "visually_checked_pdf"
                item["pdf_transcription"] = VISUAL_CHECKS[check]

    headings, procedures = section_selection(sections, diagnostics)
    terms = [
        item["matched_text"]
        for kind, items in features.items()
        if kind in {"component", "function", "program_or_mode", "control_panel"}
        for item in items
    ]
    fragments = [row["brand"], row["category"]]
    fragments.extend(
        item.get("pdf_transcription", item["quote"])
        for items in features.values()
        for item in items
    )
    fragments.extend(entry["title"] for entry in headings + procedures)
    profile = {
        "doc_id": doc_id,
        "brand": row["brand"],
        "category": row["category"],
        "device_class": row["device_class"],
        "eligible_for_index": eligible,
        "metadata_status": row["source_status"],
        "metadata_source": "v2_1_retrieval_metadata",
        "pdf_filename": document["filename"],
        "pdf_sha256": document["source_sha256"],
        "physical_page_count": len(pages),
        "sections": headings,
        "operation_and_maintenance": procedures,
        "characteristic_terms": compact(terms),
        "profile_text": "\n".join(compact(fragments)) if eligible else "",
    }
    return (
        profile,
        {"doc_id": doc_id, "features": features},
        {"doc_id": doc_id, "sections": sections},
    )


def verify_citation(doc_id, citation, page_by_id, text):
    page = page_by_id[citation["page_id"]]
    if page["doc_id"] != doc_id or page["page_num"] != citation["page_num"]:
        raise ValueError(f"Citation points to the wrong physical page: {citation}")
    if text is not None and (not text or text not in page["text"]):
        raise ValueError(f"Citation is absent from its v2 page: {citation}")


def validate_evidence(feature_rows, section_rows, model_index, pages, documents):
    visual_found = set()
    for row in feature_rows:
        for kind, items in row["features"].items():
            for item in items:
                verify_citation(row["doc_id"], item, pages, item["quote"])
                if item["matched_text"] not in item["quote"]:
                    raise ValueError(f"Feature term is absent from the excerpt: {item}")
                if item["status"] == "visually_checked_pdf":
                    visual_found.add(
                        (row["doc_id"], kind, item["key"], item["page_num"])
                    )
    if visual_found != VISUAL_CHECKS.keys():
        raise ValueError(
            f"Missing visual checks: {VISUAL_CHECKS.keys() - visual_found}"
        )
    for row in section_rows:
        doc_id = row["doc_id"]
        for item in row["sections"]:
            if item["kind"] == "pdf_outline":
                expected = documents[doc_id]["outline"][item["outline_index"] - 1]
                if [item["level"], item["quote"], item["page_num"]] != expected:
                    raise ValueError(
                        f"Outline citation differs from the audited bookmark: {item}"
                    )
                verify_citation(doc_id, item, pages, None)
            else:
                verify_citation(doc_id, item, pages, item["quote"])
    for row in model_index["documents"]:
        for designation in row["designations"]:
            for item in designation["evidence"]:
                if item["page_id"] is not None:
                    verify_citation(row["doc_id"], item, pages, item["excerpt"])


def build(output):
    checksums = fingerprint_inputs()
    pages = load_jsonl(DATA / INPUTS[0])
    diagnostics = {row["page_id"]: row for row in load_jsonl(DATA / INPUTS[1])}
    documents = {row["doc_id"]: row for row in read_json(DATA / INPUTS[2])}
    metadata = read_json(DATA / INPUTS[3])
    page_by_id = {page["page_id"]: page for page in pages}
    pages_by_doc = defaultdict(list)
    for page in pages:
        pages_by_doc[page["doc_id"]].append(page)
    if (
        len(page_by_id) != len(pages)
        or page_by_id.keys() != diagnostics.keys()
        or pages_by_doc.keys() != documents.keys()
        or len(metadata) != len(documents)
        or {row["doc_id"] for row in metadata} != documents.keys()
    ):
        raise ValueError("The document or physical page keys of the inputs differ")

    profiles, features, sections = [], [], []
    for row in metadata:
        doc_id = row["doc_id"]
        doc_pages = sorted(pages_by_doc[doc_id], key=lambda page: page["page_num"])
        if [page["page_num"] for page in doc_pages] != list(
            range(1, row["physical_page_count"] + 1)
        ):
            raise ValueError(f"Invalid sequence of physical pages: {doc_id}")
        profile, feature_row, section_row = profile_for(
            row, documents[doc_id], doc_pages, diagnostics
        )
        profiles.append(profile)
        features.append(feature_row)
        sections.append(section_row)

    model_index = build_model_index(metadata, pages_by_doc)
    validate_evidence(features, sections, model_index, page_by_id, documents)
    feature_counts = Counter()
    feature_documents = Counter()
    for record in features:
        for kind, items in record["features"].items():
            feature_counts[kind] += len(items)
            feature_documents[kind] += 1
    summary = {
        "version": VERSION,
        "inputs_sha256": checksums,
        "physical_pages_checked": len(pages),
        "documents": len(profiles),
        "profiles_eligible_for_index": sum(
            profile["eligible_for_index"] for profile in profiles
        ),
        "documents_with_features": sum(bool(row["features"]) for row in features),
        "feature_counts": dict(sorted(feature_counts.items())),
        "documents_with_feature_kind": dict(sorted(feature_documents.items())),
        "visually_checked_feature_count": len(VISUAL_CHECKS),
        "documents_with_sections": sum(bool(row["sections"]) for row in sections),
        "section_counts": dict(
            sorted(Counter(s["kind"] for r in sections for s in r["sections"]).items())
        ),
        "normalized_model_keys": len(model_index["keys"]),
        "profile_text_words": {
            "max": max(len(profile["profile_text"].split()) for profile in profiles),
            "total": sum(len(profile["profile_text"].split()) for profile in profiles),
        },
    }

    output.mkdir(parents=True, exist_ok=True)
    files = {
        "manual_profiles.jsonl": profiles,
        "device_features.jsonl": features,
        "manual_sections.jsonl": sections,
    }
    for name, rows in files.items():
        write_jsonl(output / name, rows)
    write_json(output / "model_index.json", model_index)
    write_json(output / "summary.json", summary)
    names = sorted([*files, "model_index.json", "summary.json"])
    (output / "SHA256SUMS").write_text(
        "".join(f"{sha(output / name)}  {name}\n" for name in names),
        encoding="utf-8",
        newline="\n",
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATA / "v2_2")
    output = parser.parse_args().output.resolve()
    if output == DATA.resolve() or any(
        output.is_relative_to((DATA / folder).resolve()) for folder in ("v2", "v2_1")
    ):
        parser.error("Use a separate output directory for v2.2")
    print(json.dumps(build(output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
