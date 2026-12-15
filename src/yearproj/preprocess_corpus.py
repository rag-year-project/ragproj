"""Build the page-level JSONL from the canonical PDF manifest."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import pymupdf

ROOT = Path(__file__).resolve().parents[2]


def build_corpus(pdf_dir: Path, manifest_path: Path, output: Path, render: bool) -> int:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    image_root = Path("data/corpus_pages_images")
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0

    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=output.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            for entry in manifest:
                path = pdf_dir / entry["filename"]
                with path.open("rb") as source:
                    digest = hashlib.file_digest(source, "sha256").hexdigest()
                if digest != entry["sha256"]:
                    raise ValueError(f"SHA-256 mismatch: {path}")

                doc_id = entry["doc_id"]
                page_prefix = path.stem
                with pymupdf.open(path) as document:
                    if len(document) != entry["pages_count"]:
                        raise ValueError(f"Page count mismatch: {path}")
                    for page_num, page in enumerate(document, start=1):
                        text = page.get_text("text").strip()
                        image_path = (
                            image_root / page_prefix / f"page_{page_num:03}.png"
                        )
                        if render:
                            image_file = ROOT / image_path
                            if not image_file.is_file():
                                image_file.parent.mkdir(parents=True, exist_ok=True)
                                page.get_pixmap(dpi=150, alpha=False).save(image_file)
                        row = {
                            "page_id": f"{page_prefix}_p{page_num:03}",
                            "doc_id": doc_id,
                            "page_num": page_num,
                            "text": text,
                            "char_count": len(text),
                            "image_path": image_path.as_posix(),
                            "page_width": page.rect.width,
                            "page_height": page.rect.height,
                            "has_images": bool(page.get_images()),
                        }
                        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                        count += 1
            stream.close()
            temporary.replace(output)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", type=Path, default=ROOT / "data/raw/drive_manuals")
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "data/jsons/corpus_manifest.json"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "data/jsons/corpus_pages.jsonl"
    )
    parser.add_argument(
        "--text-only", action="store_true", help="Skip rendering PNG files"
    )
    args = parser.parse_args()
    count = build_corpus(args.pdf_dir, args.manifest, args.output, not args.text_only)
    print(f"{count} pages written to {args.output}")


if __name__ == "__main__":
    main()
