"""Проверка исходных страниц корпуса перед сборкой контекста."""

import hashlib
import json
from pathlib import Path

from yearproj.config import CORPUS_DIR as DATA
from yearproj.corpus.document_ids import canonical_doc_id
from yearproj.retrieval.retrieval_v3_data import read_jsonl

PAGES = "corpus_pages.jsonl"
MANIFEST = "corpus_manifest.json"
V2_SHA256 = "ea327511d47c8c72e64887f2888299367293af39da15a9f6f1a17b1ec69c8b73"


def page_key(row):
    return row["doc_id"], row["page_id"], row["page_num"]


def load_corpus(data=DATA):
    """Return original page rows, manifest by document, and diagnostics by page."""
    base = data / "v2"
    expected = checksums(base)
    if expected[PAGES] != V2_SHA256:
        raise ValueError("Unexpected canonical v2 checksum")
    for name in (PAGES, MANIFEST, "page_diagnostics.jsonl"):
        verify_checksum(base / name, expected[name])

    manifest = json.loads((base / MANIFEST).read_bytes())
    documents = {row["doc_id"]: row for row in manifest}
    diagnostics = read_jsonl(base / "page_diagnostics.jsonl")
    by_page = {row["page_id"]: row for row in diagnostics}
    pages = read_jsonl(base / PAGES)
    if (
        len(documents) != len(manifest)
        or len(by_page) != len(diagnostics)
        or len(pages) != len(by_page)
        or {row["page_id"] for row in pages} != by_page.keys()
    ):
        raise ValueError("Duplicate or missing page/document key")

    physical_pages: dict[str, set[int]] = {doc_id: set() for doc_id in documents}
    for page in pages:
        doc_id, page_id, number = page_key(page)
        document = documents[doc_id]
        stem = Path(document["filename"]).stem
        if (
            canonical_doc_id(stem) != doc_id
            or page_id != f"{stem}_p{number:03d}"
            or number in physical_pages[doc_id]
            or page_key(by_page[page_id]) != page_key(page)
            or len(page["text"]) != page["char_count"]
        ):
            raise ValueError(f"Inconsistent source page: {page_id}")
        physical_pages[doc_id].add(number)
    for doc_id, numbers in physical_pages.items():
        if numbers != set(range(1, documents[doc_id]["pages_count"] + 1)):
            raise ValueError(f"Incomplete physical pagination: {doc_id}")
    return pages, documents, by_page


def checksums(directory, name="SHA256SUMS"):
    return {
        filename: digest
        for digest, filename in (
            line.split(maxsplit=1)
            for line in (directory / name).read_text(encoding="utf-8").splitlines()
        )
    }


def verify_checksum(path, expected):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
