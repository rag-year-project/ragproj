"""Verify the assembled corpus and reproduce the archived page experiments."""

import argparse
import json
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from yearproj.corpus.corpus_expansion import read_json, read_jsonl, validate_rows

from .corpus_context import contextual_pages
from .corpus_rag import (
    DATA,
    MANIFEST,
    PAGES,
    ROOT,
    V2_SHA256,
    checksums,
    load_corpus,
    verify_checksum,
)
from .repair_corpus_ocr import write_jsonl

PR9_HEAD = "634082401fd4f7ce12e574f9c2f4427325f5e335"
VARIANT_FILES = {"v2_1": "corpus_pages_contextual.jsonl", "v2_3": PAGES}
SIDECARS = {
    "v2_1": (
        "retrieval_metadata.json",
        "model_keys.json",
        "table_evidence.jsonl",
        "table_diagnostics.jsonl",
        "verified_table_rows.jsonl",
    ),
    "v2_2": (
        "manual_profiles.jsonl",
        "device_features.jsonl",
        "manual_sections.jsonl",
        "model_index.json",
    ),
    "v2_2/delonghi_pilot": (
        "feature_matrix.jsonl",
        "document_relations.jsonl",
        "expected_results.jsonl",
    ),
    "v2_3": (
        "technical_lexicon.json",
        "section_mapping.jsonl",
        "section_reconciliation.json",
        "page_expansions.jsonl",
        "expansion_diagnostics.jsonl",
        "device_feature_matrix.jsonl",
        "document_relations.jsonl",
        "feature_applicability.jsonl",
        "matrix_diagnostics.jsonl",
    ),
}


def experimental_pages(data, version, pages, diagnostics):
    if version == "v2_1":
        metadata = read_json(data / version / "retrieval_metadata.json")
        return list(contextual_pages(pages, metadata))
    if version != "v2_3":
        raise ValueError(f"Unknown experiment: {version}")
    traces = read_jsonl(data / version / "page_expansions.jsonl")
    by_page = {row["page_id"]: row for row in traces}
    if len(by_page) != len(traces) or by_page.keys() - diagnostics.keys():
        raise ValueError("Duplicate or unknown page in E7 trace")
    expanded = []
    for page in pages:
        trace = by_page.get(page["page_id"])
        if trace is None:
            expanded.append(page)
            continue
        suffix = "\n\n" + "\n".join(fragment["text"] for fragment in trace["fragments"])
        expanded.append({**page, "text": page["text"] + suffix})
    validate_rows(pages, expanded, traces, diagnostics)
    return expanded


def materialize(data, version, output):
    if output.resolve().is_relative_to(data.resolve()):
        raise ValueError("Write experiments outside the release data directory")
    variant_file = VARIANT_FILES[version]
    pages, _, diagnostics = load_corpus(data)
    expected = checksums(data / version)
    source = "retrieval_metadata.json" if version == "v2_1" else "page_expansions.jsonl"
    verify_checksum(data / version / source, expected[source])
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp)
        write_jsonl(
            stage / variant_file, experimental_pages(data, version, pages, diagnostics)
        )
        shutil.copyfile(data / "v2" / MANIFEST, stage / MANIFEST)
        for name in (variant_file, MANIFEST):
            verify_checksum(stage / name, expected[name])
        for name in (variant_file, MANIFEST):
            (stage / name).replace(output / name)


def validate_references(value, pages, documents, counts):
    if isinstance(value, list):
        for item in value:
            validate_references(item, pages, documents, counts)
    elif isinstance(value, dict):
        doc_id, page_id, page_num = (
            value.get(key) for key in ("doc_id", "page_id", "page_num")
        )
        if doc_id is not None and doc_id not in documents:
            raise ValueError(f"Unknown document: {doc_id}")
        if page_id is not None:
            page = pages.get(page_id)
            if (
                page is None
                or (doc_id is not None and doc_id != page["doc_id"])
                or (page_num is not None and page_num != page["page_num"])
            ):
                raise ValueError(
                    f"Incorrect physical page reference: {doc_id}, {page_id}, {page_num}"
                )
            counts["page_id_references"] += 1
        elif doc_id is not None and page_num is not None:
            if not 1 <= page_num <= documents[doc_id]["pages_count"]:
                raise ValueError(f"Physical page out of bounds: {doc_id}, {page_num}")
            counts["doc_page_references"] += 1
        for item in value.values():
            validate_references(item, pages, documents, counts)


def check_pr9():
    import hashlib

    digest = hashlib.sha256()
    obj = f"{PR9_HEAD}:data/jsons/v2/{PAGES}"
    with subprocess.Popen(
        ["git", "cat-file", "blob", obj], cwd=ROOT, stdout=subprocess.PIPE
    ) as git:
        while block := git.stdout.read(1024 * 1024):
            digest.update(block)
        if git.wait():
            raise ValueError("Fetch refs/pull/9/head from origin before checking PR #9")
    actual = digest.hexdigest()
    if actual != V2_SHA256:
        raise ValueError(f"PR #9 uses a different v2: {actual}")
    return {"head": PR9_HEAD, "sha256": actual}


def audit(data=DATA, *, pr9=False, pdf_root=None):
    rows, documents, diagnostics = load_corpus(data)
    pages = {row["page_id"]: row for row in rows}
    counts = Counter()
    with TemporaryDirectory() as temp:
        for version in VARIANT_FILES:
            materialize(data, version, Path(temp) / version)
        for version in ("v2", *SIDECARS):
            folder = data / version
            for name, digest in checksums(folder).items():
                virtual = version in VARIANT_FILES and name in (
                    VARIANT_FILES[version],
                    MANIFEST,
                )
                verify_checksum(
                    (Path(temp) / version if virtual else folder) / name, digest
                )
                counts["release_checksums"] += 1
            for name in SIDECARS.get(version, ()):
                reader = read_jsonl if name.endswith(".jsonl") else read_json
                validate_references(reader(folder / name), pages, documents, counts)
        for name, digest in checksums(data / "v2_3", "evaluation.SHA256SUMS").items():
            verify_checksum(data / "v2_3" / name, digest)
            counts["release_checksums"] += 1
    result = {
        "v2_sha256": V2_SHA256,
        "documents": len(documents),
        "physical_pages": len(pages),
        "indexable_pages": sum(row["indexable_after"] for row in diagnostics.values()),
        **counts,
    }
    if pdf_root is not None:
        import pymupdf

        for document in documents.values():
            path = pdf_root / document["filename"]
            verify_checksum(path, document["sha256"])
            with pymupdf.open(path) as pdf:
                if pdf.page_count != document["pages_count"]:
                    raise ValueError(f"PDF page count differs: {path}")
        result["pdfs_checked"] = len(documents)
    if pr9:
        result["pr9"] = check_pr9()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pr9", action="store_true")
    parser.add_argument("--pdf-root", type=Path)
    parser.add_argument("--variant", choices=VARIANT_FILES)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.variant:
        if not args.output or args.pr9 or args.pdf_root:
            parser.error(
                "--variant requires --output and runs separately from the audit"
            )
        materialize(DATA, args.variant, args.output)
    else:
        if args.output:
            parser.error("--output requires --variant")
        print(json.dumps(audit(pr9=args.pr9, pdf_root=args.pdf_root), indent=2))


if __name__ == "__main__":
    main()
