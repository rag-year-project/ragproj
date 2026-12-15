"""Build the app data from a clean research checkout, without PDF or QA files."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from yearproj.config import CORPUS_DIR, PROJECT_ROOT
from yearproj.corpus_rag import export_chunks
from yearproj.corpus_release_audit import audit, materialize

FILES = {
    "v2": (
        "corpus_manifest.json",
        "corpus_pages.jsonl",
        "document_metadata.json",
        "page_diagnostics.jsonl",
    ),
    "v2_2": ("manual_profiles.jsonl", "model_index.json"),
    "v2_3": (
        "corpus_manifest.json",
        "corpus_pages.jsonl",
        "page_expansions.jsonl",
        "section_mapping.jsonl",
        "device_feature_matrix.jsonl",
        "feature_applicability.jsonl",
        "document_relations.jsonl",
        "technical_lexicon.json",
    ),
}


def main():
    audit()
    output = PROJECT_ROOT / ".tmp/runtime"
    output.mkdir(parents=True, exist_ok=True)
    package = output / "manuals-v2-e7.zip"
    hashes = {}
    with TemporaryDirectory() as temp, ZipFile(package, "w") as archive:
        prepared = Path(temp)
        chunks = prepared / "chunks.jsonl"
        count = export_chunks(chunks)
        materialize(CORPUS_DIR, "v2_3", prepared / "v2_3")

        def add(name, data):
            hashes[name] = hashlib.sha256(data).hexdigest()
            archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)

        for version, names in FILES.items():
            root = CORPUS_DIR / version
            lines = (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
            sums = {name: digest for digest, name in (line.split() for line in lines)}
            for name in names:
                path = prepared / version / name
                key = f"{version}/{name}"
                add(key, (path if path.exists() else root / name).read_bytes())
                if hashes[key] != sums[name]:
                    raise ValueError(f"Unexpected digest for {key}")
            add(
                f"{version}/SHA256SUMS",
                "".join(f"{sums[n]}  {n}\n" for n in names).encode(),
            )
        add("chunks.jsonl", chunks.read_bytes())
        add(
            "e5.npz",
            (
                PROJECT_ROOT / "data/processed/corpus_page_embeddings_v2.npz"
            ).read_bytes(),
        )

    metadata = {
        "archive": package.name,
        "sha256": hashlib.sha256(package.read_bytes()).hexdigest(),
        "files": hashes,
    }
    (output / "assets.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(package, count, metadata["sha256"])


if __name__ == "__main__":
    main()
