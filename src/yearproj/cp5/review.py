"""Build a local expert review queue and show annotations on released page images."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any
from urllib.parse import quote

DEFAULT_DATASETS = (
    Path("data/meta/cp5/dataset.jsonl"),
    Path("data/meta/cp5/grounding.jsonl"),
)
DEFAULT_VISUAL_ROOT = Path("outputs/cp5")
DEFAULT_OUTPUT = Path("outputs/cp5-review")


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as file:
        for index, line in enumerate(file, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise TypeError(f"{path}:{index}: expected an object")
            rows.append(row)
    return rows


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def release_file(root: Path, name: str) -> Path:
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"path outside release: {name}")
    return path


def local_link(path: Path, output: Path) -> str:
    try:
        relative = os.path.relpath(path.resolve(), output.resolve())
    except ValueError:
        # Windows has no relative path between different drive letters.
        return path.resolve().as_uri()
    return quote(Path(relative).as_posix(), safe="/")


def parse_bbox(bbox: Any) -> tuple[float, float, float, float]:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError(f"invalid normalized bbox: {bbox!r}")
    if any(type(value) not in (int, float) or not 0 <= value <= 1 for value in bbox):
        raise ValueError(f"invalid normalized bbox: {bbox!r}")
    left, top, right, bottom = map(float, bbox)
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise ValueError(f"invalid normalized bbox: {bbox!r}")
    return left, top, right, bottom


class VisualRelease:
    def __init__(self, root: Path, pdf_root: Path | None = None):
        self.root = root
        self.pdf_root = pdf_root
        self.manifest = json.loads(
            (root / "visual_manifest.json").read_text(encoding="utf-8")
        )
        path = root / "visual_pages.jsonl"
        self.page_index_digest = sha256(path)
        if self.page_index_digest != self.manifest["files"]["visual_pages.jsonl"]:
            raise ValueError(
                "visual_pages.jsonl SHA-256 differs from visual_manifest.json"
            )
        self.pages: dict[tuple[str, int], dict[str, Any]] = {}
        for page in load_rows(path):
            key = page["doc_id"], page["page_num"]
            if key in self.pages:
                raise ValueError(f"duplicate release page {key}")
            self.pages[key] = page
        self.documents = {doc["doc_id"]: doc for doc in self.manifest["documents"]}
        if len(self.documents) != len(self.manifest["documents"]):
            raise ValueError("duplicate document IDs in the visual manifest")
        self.verified_files: set[tuple[Path, str]] = set()

    def verify_file(self, path: Path, expected_digest: str) -> None:
        key = path, expected_digest
        if key in self.verified_files:
            return
        if sha256(path) != expected_digest:
            raise ValueError(f"SHA-256 mismatch: {path}")
        self.verified_files.add(key)

    def original(self, doc_id: str | None) -> Path | None:
        if self.pdf_root is None or doc_id is None:
            return None
        document = self.documents[doc_id]
        pdf = release_file(
            self.pdf_root, document.get("source_filename") or document["pdf_filename"]
        )
        self.verify_file(pdf, document["pdf_sha256"])
        return pdf

    def locate(self, evidence: dict[str, Any]) -> tuple[Path, Path | None]:
        doc_id, page_num = evidence["doc_id"], evidence["page_num"]
        if type(page_num) is not int or page_num < 1:
            raise ValueError(f"invalid physical page number: {page_num!r}")
        page = self.pages.get((doc_id, page_num))
        if page is None or page["status"] != "rendered":
            raise ValueError(f"release has no rendered page {doc_id}/{page_num}")
        if "page_id" in evidence and evidence["page_id"] != page.get("page_id"):
            raise ValueError(f"page_id mismatch at {doc_id}/{page_num}")
        document = self.documents[doc_id]
        pdf_digest = document["pdf_sha256"]
        if (
            page["pdf_sha256"] != pdf_digest
            or evidence.get("pdf_sha256", pdf_digest) != pdf_digest
        ):
            raise ValueError(f"PDF SHA-256 mismatch at {doc_id}/{page_num}")
        image = release_file(self.root, page["image_path"])
        self.verify_file(image, page["image_sha256"])
        return image, self.original(doc_id)


def esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def render_region(
    evidence: dict[str, Any], release: VisualRelease, output: Path, position: int = 1
) -> str:
    image, pdf = release.locate(evidence)
    doc_id, page_num = evidence["doc_id"], evidence["page_num"]
    label = esc(f"{doc_id}, страница PDF {page_num}")
    image_link = esc(local_link(image, output))
    pdf_link = (
        f' · <a href="{esc(local_link(pdf, output))}#page={page_num}">Оригинал PDF</a>'
        if pdf
        else ""
    )
    outline = ""
    if evidence.get("bbox") is not None:
        left, top, right, bottom = parse_bbox(evidence["bbox"])
        outline = (
            '<div class="box" style="'
            f"left:{left:.6%};top:{top:.6%};width:{right - left:.6%};height:{bottom - top:.6%}"
            '" aria-hidden="true"></div>'
        )
    else:
        outline = '<span class="page-only">Доказательство без области</span>'
    return (
        "<figure>"
        f'<div class="page"><img src="{image_link}" alt="{label}" loading="lazy">{outline}</div>'
        f"<figcaption>Область {position} · {label} · {esc(evidence['type'])}<br>{esc(evidence['locator'])}<br>"
        f'<a href="{image_link}">Страница в полном размере</a>{pdf_link}</figcaption>'
        "</figure>"
    )


def render_question(row: dict[str, Any], release: VisualRelease, output: Path) -> str:
    alternatives = []
    for index, evidence_set in enumerate(row["evidence_sets"], start=1):
        regions = "".join(
            render_region(evidence, release, output, position)
            for position, evidence in enumerate(evidence_set, start=1)
        )
        alternatives.append(
            f"<h4>Комплект {index}, областей {len(evidence_set)}</h4><div class='regions'>{regions}</div>"
        )
    evidence_html = "".join(alternatives) or "<p>Комплекты не предложены.</p>"
    facts = "".join(f"<li>{esc(fact)}</li>" for fact in row["required_facts"])
    tags = esc(
        " · ".join(
            str(row[key])
            for key in ("doc_id", "task", "modality", "difficulty", "status")
        )
    )
    pdf = release.original(row["doc_id"])
    original = (
        f'<p><a href="{esc(local_link(pdf, output))}">Открыть исходный документ</a></p>'
        if pdf
        else ""
    )
    return (
        f'<article id="{esc(row["id"])}"><h2>{esc(row["id"])} · {esc(row["question"])}</h2><p>{tags}</p>{original}'
        f"<details><summary>Предлагаемый ответ и обязательные факты</summary>"
        f"<p>{esc(row['reference_answer'])}</p><ol>{facts}</ol></details>"
        f"<details><summary>Предлагаемые комплекты доказательств</summary>{evidence_html}</details></article>"
    )


STYLE = """
:root {color-scheme:light; font-family:system-ui,sans-serif; background:#fff; color:#152237}
body {max-width:76rem; margin:2rem auto; padding:0 1rem}
nav {line-height:2.1} nav a {display:inline-block; margin-right:0.6em}
a {color:#0752a2} article {border-top:1px solid #d6dfea; padding:1rem 0}
details {margin:0.7rem 0; padding:0.65rem; background:#f3f6fa} summary {cursor:pointer}
.regions {display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%,26rem),1fr)); gap:1rem}
figure {margin:0; background:#fff; border:1px solid #d6dfea}
.page {position:relative} img {width:100%; display:block}
.box {position:absolute; outline:2px solid #d31429; background:#d3142914; pointer-events:none}
.page-only {display:block; text-align:center; background:#fff0d6}
figcaption {padding:0.6rem; overflow-wrap:anywhere}
"""
REVIEW_COLUMNS = (
    "reviewer",
    "reviewed_on",
    "answer_correct",
    "facts_correct",
    "visual_required",
    "evidence_complete",
    "bbox_correct",
    "disposition",
    "notes",
)
QUEUE_KEYS = ("id", "doc_id", "status")
REVISION_COLUMNS = ("candidate_sha256", "visual_pages_sha256")


def candidate_digest(row: dict[str, Any]) -> str:
    encoded = json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def make_review(
    rows: Iterable[dict[str, Any]], release: VisualRelease, output: Path
) -> tuple[Path, Path]:
    questions = list(rows)
    identifiers = [row["id"] for row in questions]
    if not identifiers:
        raise ValueError("no questions selected")
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("duplicate question IDs in the review queue")
    index = output / "index.html"
    queue = output / "queue.csv"
    if queue.exists() or index.exists():
        raise ValueError(
            "output already contains a review queue. Choose a new --output."
        )
    nav = "".join(f'<a href="#{esc(value)}">{esc(value)}</a>' for value in identifiers)
    articles = "".join(render_question(row, release, output) for row in questions)
    output.mkdir(parents=True, exist_ok=True)
    index.write_text(
        '<!doctype html><html lang="ru"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        "<title>CP5 — экспертная проверка</title>"
        f"<style>{STYLE}</style><main><h1>CP5 — экспертная проверка</h1>"
        f"<p>Вопросов в очереди · {len(questions)}</p>"
        "<p>Сначала ответьте по оригинальному PDF. Затем раскройте предложенный ответ и области, "
        'сверьте их и заполните <a href="queue.csv">форму проверки</a>.</p>'
        f'<nav aria-label="Вопросы">{nav}</nav>{articles}</main></html>\n',
        encoding="utf-8",
    )
    with queue.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=(*QUEUE_KEYS, *REVIEW_COLUMNS, *REVISION_COLUMNS)
        )
        writer.writeheader()
        writer.writerows(
            {
                **{key: row[key] for key in QUEUE_KEYS},
                "candidate_sha256": candidate_digest(row),
                "visual_pages_sha256": release.page_index_digest,
            }
            for row in questions
        )
    return index, queue


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, action="append", help="Question JSONL, repeatable"
    )
    parser.add_argument("--visual-root", type=Path, default=DEFAULT_VISUAL_ROOT)
    parser.add_argument(
        "--pdf-root", type=Path, help="Local originals. Enables verified PDF links."
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--id", action="append", help="Only show this question ID, repeatable"
    )
    args = parser.parse_args()
    try:
        rows = [
            row for path in args.dataset or DEFAULT_DATASETS for row in load_rows(path)
        ]
        if args.id:
            selected = set(args.id)
            rows = [row for row in rows if row["id"] in selected]
            missing = selected - {row["id"] for row in rows}
            if missing:
                raise ValueError(f"unknown question IDs: {', '.join(sorted(missing))}")
        release = VisualRelease(args.visual_root, args.pdf_root)
        index, queue = make_review(rows, release, args.output)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"{error}\n")
    print(index)
    print(queue)


if __name__ == "__main__":
    main()
