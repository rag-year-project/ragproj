"""Read the canonical v2 pages and export page-grounded RAG inputs."""

import argparse
import re
from pathlib import Path

from yearproj.corpus.corpus_expansion import read_json, read_jsonl, sha
from yearproj.corpus.corpus_io import write_jsonl
from yearproj.corpus.document_ids import canonical_doc_id

from .config import CORPUS_DIR as DATA
from .config import PROJECT_ROOT as ROOT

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

    manifest = read_json(base / MANIFEST)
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

    physical_pages = {doc_id: set() for doc_id in documents}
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
    if sha(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def source_fields(page, document):
    return {
        "doc_id": page["doc_id"],
        "page_id": page["page_id"],
        "page_num": page["page_num"],
        "pdf_filename": document["filename"],
        "pdf_sha256": document["sha256"],
        "pdf_url": document["drive_url"],
    }


def iter_chunks(pages, documents, diagnostics, metadata, *, size=1200, overlap=150):
    """Yield page-local character slices, with stable IDs and exact source offsets."""
    if size < 1 or not 0 <= overlap < size:
        raise ValueError("Require 0 <= overlap < size")
    for page in pages:
        doc_id, page_id, _ = page_key(page)
        if not (
            diagnostics[page_id]["indexable_after"]
            and metadata[doc_id]["usable_as_filter"]
        ):
            continue
        text = page["text"]
        start = 0
        while start < len(text):
            end = min(start + size, len(text))
            if end < len(text):
                # Prefer the last word boundary in the closing quarter of the window.
                floor = max(start + overlap + 1, end - size // 4)
                boundary = max(
                    text.rfind(mark, floor, end) for mark in ("\n", " ", "\t")
                )
                if boundary != -1:
                    end = boundary + 1
            snippet = text[start:end]
            if re.search(r"\w", snippet):
                yield {
                    **source_fields(page, documents[doc_id]),
                    "kind": "page_text",
                    "chunk_id": f"{page_id}:{start}-{end}",
                    "text": snippet,
                    "start_char": start,
                    "end_char": end,
                    "text_source": diagnostics[page_id]["text_source"],
                }
            if end == len(text):
                break
            start = end - overlap


def iter_table_rows(rows, pages, documents):
    """Expose visually transcribed rows with labels, values, and physical citations."""
    for row in rows:
        page = pages[row["page_id"]]
        if (
            page_key(page) != page_key(row)
            or row["source"] != "visually_transcribed_from_pdf"
        ):
            raise ValueError(f"Invalid verified table row: {row}")
        cell_text = "\n".join(
            f"{label}: {value}"
            for label, value in zip(row["column_labels"], row["text"], strict=True)
        )
        yield {
            **source_fields(page, documents[row["doc_id"]]),
            "kind": "verified_table_row",
            "chunk_id": f"{row['page_id']}:table-{row['table_num']}:row-{row['table_row']}",
            "text": cell_text,
            "text_source": row["source"],
            "table_num": row["table_num"],
            "table_row": row["table_row"],
        }


def export_chunks(output, *, data=DATA, size=1200, overlap=150):
    base_rows, documents, diagnostics = load_corpus(data)
    sidecars = data / "v2_1"
    expected = checksums(sidecars)
    for name in ("retrieval_metadata.json", "verified_table_rows.jsonl"):
        verify_checksum(sidecars / name, expected[name])
    metadata = {
        row["doc_id"]: row for row in read_json(sidecars / "retrieval_metadata.json")
    }
    rows = read_jsonl(sidecars / "verified_table_rows.jsonl")
    sources = {page["page_id"]: page for page in base_rows}
    if output.resolve().is_relative_to(data.resolve()):
        raise ValueError("Write generated chunks outside the release data directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    records = [
        *iter_chunks(
            base_rows, documents, diagnostics, metadata, size=size, overlap=overlap
        ),
        *iter_table_rows(rows, sources, documents),
    ]
    write_jsonl(output, records)
    return len(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / ".tmp/rag/chunks.jsonl")
    parser.add_argument("--size", type=int, default=1200)
    parser.add_argument("--overlap", type=int, default=150)
    args = parser.parse_args()
    print(
        f"{export_chunks(args.output, size=args.size, overlap=args.overlap)} records -> {args.output}"
    )


if __name__ == "__main__":
    main()
