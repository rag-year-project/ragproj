"""Снимки экспериментов, слепой экспорт и адаптер внешних JSONL."""

import json
import math
import platform
import re
from collections.abc import Iterator
from functools import cache
from hashlib import sha256
from pathlib import Path

from yearproj.config import LEXICAL_CONFIG

from .inputs import (
    CHUNKS,
    MANIFEST,
    PAGES,
    ROOT,
    bank,
    digest,
    eligible,
    encode,
    fingerprint,
    index,
    read,
    write,
)
from .metrics import score

CONTEXT = {"A": "text", "B": "image", "C": "mixed", "D": "image", "E": "mixed"}
VISUAL = ROOT / "outputs/cp5"


@cache
def universe() -> set[tuple[str, int]]:
    return eligible()


def controls(rows: list[dict], mode: str, pool: str = "common") -> dict:
    return {
        "schema": "cp5.1",
        "questions": fingerprint(rows),
        "corpus": digest(PAGES),
        "pdf_manifest": digest(MANIFEST),
        "chunks": digest(CHUNKS),
        "mode": mode,
        "pool": pool,
        "top_k": 10,
        "seed": 42,
        "lexical": digest(LEXICAL_CONFIG),
        "lock": digest(ROOT / "uv.lock"),
    }


def align(rows: list[dict], preds: list[dict]) -> list[dict]:
    found = index(preds)
    if found.keys() != index(rows).keys():
        raise ValueError("Разные множества вопросов")
    return [found[r["id"]] for r in rows]


def check(
    rows: list[dict], preds: list[dict], mode: str, pages: set[tuple[str, int]]
) -> None:
    docs = {d for d, _ in pages}
    localized = [
        p.get("grounding_evaluated", False) or any("regions" in h for h in p["hits"])
        for p in preds
    ]
    if any(localized) and not all(localized):
        raise ValueError("Отметьте grounding_evaluated и при промахе локализатора")
    for r, p in zip(rows, preds, strict=True):
        score(r, p, 10)
        scope = set(p["scope"])
        if (
            not scope <= docs
            or len(scope) != len(p["scope"])
            or not set(p.get("document_hits", [])) <= docs
        ):
            raise ValueError("Неверный список MAN")
        if mode == "oracle":
            expected = {r["doc_id"]}
        elif mode == "end_to_end":
            expected = docs
        elif mode == "routed":
            expected = set(p["document_hits"][:5])
            if len(expected) != 5:
                raise ValueError("Нужны пять разных MAN маршрутизатора")
        else:
            raise ValueError(mode)
        if scope != expected:
            raise ValueError(f"{r['id']}: неверная область поиска")
        keys = {(h["doc_id"], h["page_num"]) for h in p["hits"]}
        if (
            len(keys) != len(p["hits"])
            or len(keys) > 10
            or not keys <= pages
            or any(d not in scope for d, _ in keys)
        ):
            raise ValueError(
                f"{r['id']}: повтор, превышение бюджета или страница вне области"
            )
        if ("answer" in p or "assessment" in p) and not isinstance(
            p.get("answer"), str
        ):
            raise ValueError("Нет ответа для оценки")
        review = p.get("assessment") or {}
        if review.get("source") == "llm" and not all(
            review.get(k)
            for k in ("model", "revision", "prompt_sha256", "config_sha256")
        ):
            raise ValueError("Не указана версия судьи, конфигурации или промпта")
        if review.get("source") == "human" and not review.get("reviewer"):
            raise ValueError("Укажите эксперта")


def pool_pages(pool: str) -> set[tuple[str, int]]:
    if pool == "common":
        return universe()
    if pool == "rendered":
        return set(visual_pages())
    raise ValueError(pool)


def save(
    path: Path, name: str, rows: list[dict], preds: list[dict], mode: str, system: dict
) -> None:
    from .reporting import report

    preds = align(rows, preds)
    pool = system.get("pool", "common")
    pages = pool_pages(pool)
    check(rows, preds, mode, pages)
    path.mkdir(parents=True, exist_ok=False)
    write(path / "predictions.jsonl", preds)
    report(rows, preds, path, pages=pages)
    meta = {
        "bank": name,
        "controls": controls(rows, mode, pool),
        "system": system,
        "python": platform.python_version(),
        "predictions": fingerprint(preds),
    }
    (path / "run.json").write_text(encode(meta) + "\n", encoding="utf-8")


def load(path: Path) -> tuple[dict, list[dict], list[dict]]:
    meta = json.loads((path / "run.json").read_bytes())
    rows = bank(meta["bank"])
    preds = align(rows, read(path / "predictions.jsonl"))
    mode = meta["controls"]["mode"]
    pool = meta["controls"]["pool"]
    if (
        controls(rows, mode, pool) != meta["controls"]
        or fingerprint(preds) != meta["predictions"]
        or meta["system"].get("visual_manifest", None) is not None
        and meta["system"]["visual_manifest"] != digest(VISUAL / "visual_manifest.json")
    ):
        raise ValueError("Изменились условия или результаты прогона")
    check(rows, preds, mode, pool_pages(pool))
    return meta, rows, preds


def requests(rows: list[dict], preds: list[dict], mode: str) -> list[dict]:
    return [
        {
            "id": r["id"],
            "question": r["question"],
            "allowed_docs": sorted(p["scope"]) if mode != "end_to_end" else None,
            "top_k": 10,
        }
        for r, p in zip(rows, preds, strict=True)
    ]


def visual_pages() -> dict:
    path = VISUAL / "visual_manifest.json"
    audit = json.loads((VISUAL / "visual_corpus_audit.json").read_bytes())
    files = json.loads(path.read_bytes())["files"]
    if (
        not audit["complete"]
        or audit["manifest_sha256"] != digest(path)
        or digest(VISUAL / "visual_pages.jsonl") != files["visual_pages.jsonl"]
    ):
        raise ValueError("Нужен проверенный выпуск Visual Corpus")
    pdf = {d["doc_id"]: d["sha256"] for d in json.loads(MANIFEST.read_bytes())}
    result = {}
    for p in read(VISUAL / "visual_pages.jsonl"):
        if p["status"] == "rendered":
            if pdf[p["doc_id"]] != p["pdf_sha256"]:
                raise ValueError(p["page_id"])
            result[p["doc_id"], p["page_num"]] = p
    if not universe() <= result.keys():
        raise ValueError("Не все страницы доступны")
    return result


def request_hash(rows: list[dict], preds: list[dict], mode: str) -> str:
    return sha256(
        "".join(encode(r) + "\n" for r in requests(rows, preds, mode)).encode()
    ).hexdigest()


def export(
    path: Path,
    output: Path,
    configuration: str | None,
    pool: str = "common",
    *,
    include_regions: bool = False,
) -> None:
    meta, rows, preds = load(path)
    mode = meta["controls"]["mode"]
    if not configuration:
        if meta["system"]["method"] != "bm25":
            raise ValueError("Для общей маршрутизации нужен BM25")
        visual = visual_pages()
        output.mkdir(parents=True, exist_ok=False)
        write(output / "queries.jsonl", requests(rows, preds, mode))
        write(output / "index.jsonl", (visual[key] for key in sorted(pool_pages(pool))))
        (output / "protocol.json").write_text(
            encode(
                {
                    "pool": pool,
                    "mode": mode,
                    "queries_sha256": digest(output / "queries.jsonl"),
                    "index_sha256": digest(output / "index.jsonl"),
                    "visual_manifest": digest(VISUAL / "visual_manifest.json"),
                }
            ),
            encoding="utf-8",
        )
        return
    write(
        output,
        contexts(meta, rows, preds, configuration, include_regions=include_regions),
    )


def contexts(
    meta: dict,
    rows: list[dict],
    preds: list[dict],
    configuration: str,
    *,
    include_regions: bool = False,
) -> Iterator[dict]:
    """Reconstruct the exact input independently of external generation results."""
    if configuration != meta["system"].get("configuration") and not (
        configuration in ("A", "B", "C") and meta["system"]["method"] == "bm25"
    ):
        raise ValueError("Несовместимые retrieval и контекст")
    kind = CONTEXT[configuration]
    texts = (
        {(p["doc_id"], p["page_num"]): p["text"] for p in read(PAGES)}
        if kind != "image"
        else {}
    )
    images = visual_pages() if kind != "text" else {}

    def context(hit: dict) -> dict:
        key = hit["doc_id"], hit["page_num"]
        item = {"doc_id": key[0], "page_num": key[1]}
        if texts and key in texts:
            item["text"] = texts[key]
        if include_regions and hit.get("regions") and images:
            item["regions"] = hit["regions"]
        if images:
            page = images[key]
            if digest(VISUAL / page["image_path"]) != page["image_sha256"]:
                raise ValueError(page["image_path"])
            item.update(
                image_path=page["image_path"], image_sha256=page["image_sha256"]
            )
        return item

    for r, p in zip(rows, preds, strict=True):
        yield {
            "id": r["id"],
            "question": r["question"],
            "contexts": [context(h) for h in p["hits"]],
        }


def attach(
    path: Path, output: Path, config: dict, records: list[dict], generation: bool
) -> None:
    meta, rows, base = load(path)
    system = meta["system"].copy()
    mode = meta["controls"]["mode"]
    letter = config["configuration"]
    if (
        not config.get("model")
        or not config.get("revision")
        or not isinstance(config.get("parameters"), dict)
        or type(config.get("seed")) is not int
        or config.get("seed") != 42
    ):
        raise ValueError("Нужны model, revision, parameters, seed=42")
    preds = []
    if "generation" in system:
        raise ValueError("Используйте исходный прогон без генерации")
    if generation:
        if (
            letter not in CONTEXT
            or not re.fullmatch("[0-9a-f]{64}", config.get("prompt_sha256", ""))
            or not {"max_tokens", "temperature", "context_tokens"}
            <= config["parameters"].keys()
        ):
            raise ValueError("Не задан протокол генерации")
        params = config["parameters"]
        if (
            any(
                type(params[k]) is not int or params[k] <= 0
                for k in ("max_tokens", "context_tokens")
            )
            or type(params["temperature"]) not in (int, float)
            or not math.isfinite(params["temperature"])
            or params["temperature"] < 0
        ):
            raise ValueError("Некорректный бюджет генерации или температура")
        if letter != system.get("configuration") and not (
            letter in ("A", "B", "C") and system["method"] == "bm25"
        ):
            raise ValueError(letter)
        expected = sha256()
        for record in contexts(
            meta,
            rows,
            base,
            letter,
            include_regions=params.get("include_regions", False),
        ):
            expected.update((encode(record) + "\n").encode())
        if config.get("contexts_sha256") != expected.hexdigest():
            raise ValueError("Контекст не соответствует экспорту генератора")
        system.update(configuration=letter, generation=config)
        fields = {
            "answer",
            "assessment",
            "generation_ms",
            "total_ms",
            "peak_rss_bytes",
            "citations",
            "claims",
            "status",
        }
    else:
        if (
            system["method"] != "bm25"
            or letter not in ("D", "E")
            or "generation" in system
        ):
            raise ValueError("Для D/E нужен базовый поиск BM25 без генерации")
        if (
            config.get("queries_sha256") != request_hash(rows, base, mode)
            or config.get("mode") != mode
            or config.get("visual_manifest") != digest(VISUAL / "visual_manifest.json")
        ):
            raise ValueError(
                "Режим, запросы или визуальный выпуск не совпадают с экспортом"
            )
        visual = visual_pages()
        pool = config["pool"]
        index_hash = sha256()
        for key in sorted(pool_pages(pool)):
            index_hash.update((encode(visual[key]) + "\n").encode())
        if config.get("index_sha256") != index_hash.hexdigest():
            raise ValueError("Индекс не соответствует экспорту")
        system = {
            "method": "visual" if letter == "D" else "hybrid",
            "pool": pool,
            "configuration": letter,
            "retriever": config,
        }
        fields = {"hits", "retrieval_ms", "peak_rss_bytes", "grounding_evaluated"}
    if letter != "A":
        manifest = digest(VISUAL / "visual_manifest.json")
        if system.get("visual_manifest", manifest) != manifest:
            raise ValueError("Изменился визуальный выпуск")
        system["visual_manifest"] = manifest
    for p, x in zip(base, align(rows, records), strict=True):
        if set(x) - fields - {"id"} or ("answer" if generation else "hits") not in x:
            raise ValueError(f"Недопустимые поля {x['id']}")
        item = p.copy() if generation else {"id": p["id"], "scope": p["scope"]}
        if not generation and mode == "routed":
            item["document_hits"] = p["document_hits"]
        preds.append({**item, **x})
    save(output, meta["bank"], rows, preds, mode, system)


def paired(left: Path, right: Path) -> dict:
    from .statistics import compare

    a, rows, pa = load(left)
    b, _, pb = load(right)
    if a["controls"] != b["controls"] or any(
        set(p["scope"]) != set(q["scope"]) for p, q in zip(pa, pb, strict=True)
    ):
        raise ValueError("Несопоставимые срезы, режимы или области")
    x, y = a["system"], b["system"]
    for p, q in zip(pa, pb, strict=True):
        la, lb = p.get("assessment") or {}, q.get("assessment") or {}
        if la.get("source") == lb.get("source") == "llm" and any(
            la[k] != lb[k]
            for k in ("model", "revision", "prompt_sha256", "config_sha256")
        ):
            raise ValueError("Разные версии судьи")
    if (
        x.get("visual_manifest")
        and y.get("visual_manifest")
        and x["visual_manifest"] != y["visual_manifest"]
    ):
        raise ValueError("Разные визуальные выпуски")
    if any("generation" in s for s in (x, y)) and (
        any("generation" not in s for s in (x, y))
        or any(
            x["generation"][k] != y["generation"][k]
            for k in ("parameters", "seed", "model", "revision", "prompt_sha256")
        )
    ):
        raise ValueError("Разные условия генерации")
    return {"left": a, "right": b, "comparison": compare(rows, pa, pb, seed=42)}
