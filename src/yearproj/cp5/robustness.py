"""Контролируемый стресс-тест маршрутизации BM25 на открытом банке CP5."""

import argparse
import gzip
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from math import ceil, fsum
from pathlib import Path
from statistics import median
from time import perf_counter

from yearproj.config import LEXICAL_CONFIG
from yearproj.retrieval.rag_retrieval import RetrievalBackend
from yearproj.retrieval.retrieval_context import exact_model_pattern, model_key
from yearproj.retrieval.retrieval_v3_data import Release
from yearproj.retrieval.staged_retrieval import (
    Query,
    category_key,
    content_query,
    extract_query,
    rrf,
)

from .adapters import backend
from .inputs import BANK, CHUNKS, MANIFEST, PAGES, bank, digest, encode, fingerprint
from .metrics import CUTOFFS, RANK_METRICS, Record
from .reporting import aligned_scores
from .statistics import compare

_CONFIRMED = {"documented_scope", "matched_pdf_text"}
_WRONG_CODE = "ZZZ000CP5"
_TOKEN_REPLACEMENTS = (
    (r"\bна схеме\b", "в описании"),
    (r"\bна рисунке\b", "в тексте"),
    (r"\bпо рисунку\b", "по тексту"),
    (r"\bпо графику\b", "по таблице"),
    (r"\bна фотографии\b", "на схеме"),
    (r"\bв таблице\b", "в разделе"),
    (r"\bна чертеже\b", "на фотографии"),
)
_VARIANTS = (
    "wrong_brand",
    "wrong_category",
    "omitted_model",
    "unknown_model",
    "ambiguous_model",
    "conflicting_metadata",
    "imprecise_text",
    "multi_page",
)


@dataclass(frozen=True)
class Case:
    """Запрос для системы и справочная запись для последующей оценки."""

    reference: Record
    clean: Query
    stress: Query


def _unique_models(release: Release, doc: str) -> list[str]:
    return sorted(
        (
            key
            for key, entries in release.model_keys.items()
            if {e["doc_id"] for e in entries} == {doc}
            and all(e["status"] in _CONFIRMED for e in entries)
        ),
        key=lambda key: (-len(key), key),
    )


def _strip_models(text: str, keys: list[str]) -> str:
    for key in keys:
        text = re.sub(exact_model_pattern(key).pattern, "", text, flags=re.IGNORECASE)
    return " ".join(text.split())


def _imprecise(text: str) -> str | None:
    for pattern, substitute in _TOKEN_REPLACEMENTS:
        edited, count = re.subn(pattern, substitute, text, count=1, flags=re.IGNORECASE)
        if count:
            return edited
    return None


def cases(rows: list[Record], release: Release) -> dict[str, list[Case]]:
    """Имитировать подсказки пользователя отдельно от реального поиска."""
    scenarios: dict[str, list[Case]] = {name: [] for name in ("clean", *_VARIANTS)}
    grouped = defaultdict(Counter)
    for profile in release.profiles.values():
        if profile["eligible_for_index"] and profile["brand"] and profile["category"]:
            grouped[model_key(profile["brand"])][profile["category"]] += 1
    brand_counts = {
        profile["brand"]: grouped[model_key(profile["brand"])]
        for profile in release.profiles.values()
        if model_key(profile["brand"]) in grouped
    }

    def pick(values: list[tuple[int, str]]) -> str | None:
        return min(values, key=lambda pair: (-pair[0], pair[1]))[1] if values else None

    for row in rows:
        doc, question = row["doc_id"], row["question"]
        profile = release.profiles[doc]
        brand, category = profile["brand"], profile["category"]
        brand_id, cat_id = model_key(brand), category_key(category)
        models = _unique_models(release, doc)
        literal = extract_query(question, release).model
        clean_model = (
            literal if model_key(literal) in models else (models[0] if models else "")
        )
        clean = Query(
            content_query(question, brand, category), brand, category, clean_model
        )

        def add(
            name: str, query: Query, row: Record = row, clean: Query = clean
        ) -> None:
            scenarios[name].append(Case(row, clean, query))

        add("clean", clean)
        if brand_id and cat_id:
            bad_brand = pick(
                [
                    (
                        sum(
                            n
                            for cat, n in values.items()
                            if category_key(cat) == cat_id
                        ),
                        candidate,
                    )
                    for candidate, values in brand_counts.items()
                    if model_key(candidate) != brand_id
                    and any(category_key(cat) == cat_id for cat in values)
                ]
            )
            if bad_brand:
                add("wrong_brand", replace(clean, brand=bad_brand))

            bad_category = pick(
                [
                    (count, candidate)
                    for candidate, count in grouped[brand_id].items()
                    if category_key(candidate) != cat_id
                ]
            )
            if bad_category:
                add("wrong_category", replace(clean, category=bad_category))

            conflict = sorted(
                (count, peer_brand, peer_cat)
                for peer_brand, categories in brand_counts.items()
                if model_key(peer_brand) != brand_id
                for peer_cat, count in categories.items()
                if category_key(peer_cat) != cat_id
            )
            if clean_model and conflict:
                _, peer_brand, peer_cat = min(
                    conflict, key=lambda item: (-item[0], *item[1:])
                )
                add(
                    "conflicting_metadata",
                    replace(clean, brand=peer_brand, category=peer_cat),
                )

        without_models = _strip_models(clean.text, models)
        if clean_model:
            add("omitted_model", replace(clean, text=without_models, model=""))
            add("unknown_model", replace(clean, text=without_models, model=_WRONG_CODE))

        ambiguous = sorted(
            key
            for key, entries in release.model_keys.items()
            if doc in (docs := {e["doc_id"] for e in entries})
            and len(docs) > 1
            and all(
                model_key(release.profiles[peer]["brand"]) == brand_id
                and category_key(release.profiles[peer]["category"]) == cat_id
                for peer in docs
            )
        )
        if ambiguous:
            add(
                "ambiguous_model",
                replace(clean, text=without_models, model=ambiguous[0]),
            )

        if (edited := _imprecise(clean.text)) is not None:
            add("imprecise_text", replace(clean, text=edited))
        if row["evidence_sets"] and all(
            len({(e["doc_id"], e["page_num"]) for e in option}) > 1
            for option in row["evidence_sets"]
        ):
            add("multi_page", clean)
    return scenarios


def _fused(left: list, right: list, k: int) -> list:
    scores = rrf([(left, 1.0), (right, 1.0)], constant=10)
    # Preserve the input order for equal scores, beginning with the global ranking.
    ordered = list(dict.fromkeys([*right, *left]))
    return sorted(ordered, key=lambda item: -scores[item])[:k]


def search(engine: RetrievalBackend, query: Query, *, k: int = 10) -> dict[str, Record]:
    """Сравнить жёсткую маршрутизацию, глобальный поиск и условный RRF."""
    start = perf_counter()
    hard = engine.lexical.search(query, engine.plan, top_k=k)
    hard_end = perf_counter()
    global_plan = replace(engine.plan, mode="soft", restrict_context=False)
    broad = engine.lexical.search(
        replace(query, brand="", category=""), global_plan, top_k=k
    )
    broad_end = perf_counter()

    def pages(result) -> list[tuple[str, int]]:
        return [(hit.doc_id, hit.page_num) for hit in result.pages]

    def documents(result) -> list[str]:
        return [hit.doc_id for hit in result.manuals]

    def prediction(page_hits, document_hits, scope, latency, *, fallback, model_status):
        return {
            "hits": [{"doc_id": doc, "page_num": page} for doc, page in page_hits],
            "document_hits": document_hits[:k],
            "scope": sorted(scope or ()),
            "retrieval_ms": latency * 1000,
            "fallback": fallback,
            "model_status": model_status,
        }

    hard_docs, broad_docs = documents(hard), documents(broad)
    hard_pages, broad_pages = pages(hard), pages(broad)
    triggered = bool(
        broad_pages
        and (not hard_pages or (broad_docs and broad_docs[0] not in hard.scope))
    )
    blended_pages = _fused(hard_pages, broad_pages, k) if triggered else hard_pages
    blended_docs = _fused(hard_docs[:k], broad_docs[:k], k) if triggered else hard_docs
    hard_scope = hard.effective_page_scope
    broad_scope = broad.effective_page_scope
    output = {
        "hard": prediction(
            hard_pages,
            hard_docs,
            hard_scope,
            hard_end - start,
            fallback=hard.fallback,
            model_status=hard.model_status,
        ),
        "global": prediction(
            broad_pages,
            broad_docs,
            broad_scope,
            broad_end - hard_end,
            fallback=False,
            model_status=broad.model_status,
        ),
        "soft_fallback": prediction(
            blended_pages,
            blended_docs,
            (hard_scope or frozenset()) | (broad_scope or frozenset())
            if triggered
            else hard_scope,
            perf_counter() - start,
            fallback=triggered,
            model_status=hard.model_status,
        ),
    }
    return output


def _summary(rows: list[Record], predictions: list[Record]) -> Record:
    scores = aligned_scores(rows, predictions)
    metrics = {}
    for metric in RANK_METRICS:
        for k in CUTOFFS:
            key = f"{metric}@{k}"
            values = [score[key] for score in scores if score[key] is not None]
            metrics[key] = {
                "n": len(values),
                "sum": fsum(values),
                "mean": fsum(values) / len(values) if values else None,
            }
    times = sorted(pred["retrieval_ms"] for pred in predictions)
    return {
        "questions": len(rows),
        "metrics": metrics,
        "retrieval_ms": {
            "n": len(times),
            "p50": median(times) if times else None,
            "p95": times[ceil(0.95 * len(times)) - 1] if times else None,
        },
        "scope_includes_source": sum(
            row["doc_id"] in pred["scope"]
            for row, pred in zip(rows, predictions, strict=True)
        ),
        "fallbacks": sum(pred["fallback"] for pred in predictions),
        "model_statuses": dict(
            sorted(Counter(pred["model_status"] for pred in predictions).items())
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--traces", type=Path, help="Сохранить подробные ранги в JSONL.GZ"
    )
    args = parser.parse_args()
    if args.output.exists() or (args.traces is not None and args.traces.exists()):
        parser.error("Укажите новые пути для результатов")
    rows = bank("visual")
    engine = backend("bm25")
    if model_key(_WRONG_CODE) in engine.lexical.release.model_keys:
        raise RuntimeError("Контрольный неизвестный код есть в индексе")
    scenarios = cases(rows, engine.lexical.release)
    cached: dict[Query, dict[str, Record]] = {}
    result: Record = {
        "bank": "visual development candidates",
        "questions": len(rows),
        "pool_pages": len(engine.lexical.pages),
        "plan": asdict(engine.plan),
        "inputs_sha256": {
            path.name: digest(path)
            for path in (
                BANK / "dataset.jsonl",
                BANK / "grounding.jsonl",
                MANIFEST,
                PAGES,
                CHUNKS,
                LEXICAL_CONFIG,
            )
        },
        "scenarios": {},
    }
    traces = []
    for name, entries in scenarios.items():
        selected = [case.reference for case in entries]
        runs: dict[str, list[Record]] = defaultdict(list)
        for case in entries:
            for q in (case.clean, case.stress):
                if q not in cached:
                    cached[q] = search(engine, q)
            clean, stress = cached[case.clean], cached[case.stress]
            qid = case.reference["id"]
            runs["clean_hard"].append(dict(id=qid, **clean["hard"]))
            for route, prediction in stress.items():
                runs[route].append(dict(id=qid, **prediction))
            traces.append(
                {
                    "scenario": name,
                    "id": qid,
                    "clean_query": asdict(case.clean),
                    "stress_query": asdict(case.stress),
                    "routes": {"clean_hard": clean["hard"], **stress},
                }
            )
        scope = {
            "questions": len(selected),
            "skipped": len(rows) - len(selected),
            "routes": {
                route: _summary(selected, predictions)
                for route, predictions in runs.items()
            },
            "paired": {},
        }
        if selected:
            for a, b in (
                ("clean_hard", "hard"),
                ("hard", "soft_fallback"),
                ("hard", "global"),
            ):
                bootstrap = compare(selected, runs[a], runs[b])
                scope["paired"][f"{b}_minus_{a}"] = {
                    key: bootstrap["overall"]["metrics"][key]
                    for key in (
                        "cer@1",
                        "cer@5",
                        "cer@10",
                        "recall@10",
                        "document_recall@10",
                    )
                }
        result["scenarios"][name] = scope
    result["trace_rows"] = len(traces)
    result["ranks_sha256"] = fingerprint(
        [
            [
                t["scenario"],
                t["id"],
                [
                    [key, p["hits"], p["document_hits"]]
                    for key, p in sorted(t["routes"].items())
                ],
            ]
            for t in traces
        ]
    )
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    if args.traces:
        with gzip.open(args.traces, "xt", encoding="utf-8") as stream:
            for trace in traces:
                stream.write(encode(trace) + "\n")


if __name__ == "__main__":
    main()
