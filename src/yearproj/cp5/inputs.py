"""Открытые срезы и проверяемые артефакты. Скрытого теста в загрузчике нет."""

import json
from collections.abc import Iterable
from hashlib import file_digest, sha256
from pathlib import Path

from yearproj.config import CORPUS_DIR
from yearproj.config import PROJECT_ROOT as ROOT
from yearproj.retrieval.dense_pipeline import load_dense_corpus

WORK = ROOT / "outputs/cp5-eval"
ARCHIVE = ROOT / "reports/benchmark_finalization"
BANK = ROOT / "data/meta/cp5"
CHUNKS = WORK / "chunks.jsonl"
SNAPSHOT = WORK / "e7"
MANIFEST = CORPUS_DIR / "v2/corpus_manifest.json"
PAGES = CORPUS_DIR / "v2/corpus_pages.jsonl"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def encode(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def fingerprint(value: object) -> str:
    return sha256(encode(value).encode()).hexdigest()


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as src:
        return [json.loads(line) for line in src]


def write(path: Path, rows: Iterable[dict]) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as out:
        for row in rows:
            print(encode(row), file=out)


def index(rows: list[dict]) -> dict[str, dict]:
    result = {r["id"]: r for r in rows}
    if (
        not result
        or len(result) != len(rows)
        or not all(isinstance(s, str) and s.strip() for s in result)
    ):
        raise ValueError("Пустой набор, неверный или повторный id")
    return result


def eligible() -> set[tuple[str, int]]:
    pinned = json.loads((ARCHIVE / "open_rankings_manifest.json").read_bytes())
    if digest(CHUNKS) != pinned["chunks_sha256"]:
        raise ValueError("Нужны закреплённые чанки v2")
    _, pages, _ = load_dense_corpus(CORPUS_DIR, CHUNKS)
    return {(p.doc_id, p.page_num) for p in pages}


def bank(name: str) -> list[dict]:
    if name == "visual":
        from .dataset import validate

        rows = read(BANK / "dataset.jsonl") + read(BANK / "grounding.jsonl")
        validate(rows)
        if any(r["split"] != "development" or r["status"] != "candidate" for r in rows):
            raise ValueError(
                "В открытом расширении допустимы только кандидаты development"
            )
    elif name in ("development", "validation"):
        rows = []
        for r in read(ARCHIVE / "ai/ai_reviewed.jsonl"):
            if r["split"] != name:
                continue
            multi = all(len(s) > 1 for s in r["evidence_sets"])
            task = (
                "multi_page"
                if multi
                else (
                    "image_only"
                    if r["modality"] == "Image" and r["visual_required"]
                    else "mixed"
                    if r["visual_required"]
                    else "text_only"
                    if r["modality"] == "Text" and r["visual_required"] is False
                    else "unknown"
                )
            )
            rows.append(
                dict(
                    r,
                    doc_id=r["coverage_doc_id"],
                    task=task,
                    difficulty="unknown",
                    required_facts=[],
                    status="ai_reviewed",
                )
            )
        if len(rows) != {"development": 123, "validation": 46}[name]:
            raise ValueError("Неверный размер архивного среза")
    else:
        raise ValueError(name)
    index(rows)
    docs = {d["doc_id"]: d for d in json.loads(MANIFEST.read_bytes())}
    for r in rows:
        doc = docs[r["doc_id"]]
        if r.get("pdf_sha256", doc["sha256"]) != doc["sha256"] or any(
            e["doc_id"] != r["doc_id"] or not 1 <= e["page_num"] <= doc["pages_count"]
            for s in r["evidence_sets"]
            for e in s
        ):
            raise ValueError(r["id"])
    return rows
