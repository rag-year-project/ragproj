"""Сравнить поисковую выдачу и контекст на открытом банке и архивном Gold v2."""

import argparse
import csv
import gzip
import json
import platform
import unicodedata
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict
from functools import lru_cache
from hashlib import file_digest
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from typing import get_args

from evaluate_checkpoint3 import _gold, _predictions
from regrade_lexical_pilot import ROOT, _approved_gold

from yearproj.context.context_builder import (
    ContextBuilder,
    ContextResult,
    render_context,
)
from yearproj.evaluation.evaluation_pipeline import GoldQuestion, RankedRun, score
from yearproj.generation.rag_prompt import PromptVersion
from yearproj.retrieval.rag_retrieval import RetrievalBackend
from yearproj.retrieval.retrieval_contract import RankedHit, unique_pages
from yearproj.retrieval.staged_retrieval import Query

BANK = ROOT / "data/meta/benchmark_pilot_v1/development_validation.jsonl"
OVERLAY = ROOT / "data/meta/benchmark_pilot_v1_review/gold_v2_overlay.json"
DENSE_ARCHIVE = ROOT / "reports/dense_gold_v2/e5_q3.json"
GOLD_QUERIES = ROOT / "data/meta/lexical_v3/query_scenarios.csv"
METHODS = ("bm25", "tfidf", "e5")
OPEN_BUDGET = 16384
GOLD_BUDGETS = (8192, 16384, 32768)
COLUMNS = (
    "confirmed_recall_5",
    "confirmed_recall_10",
    "confirmed_cer_10",
    "draft_sufficiency_10",
    "matched_scope",
    "bank_target_man_in_scope",
    "lost_positive_page_fraction",
    "lost_top10_page_fraction",
    "literal_anchor_fraction",
    "literal_anchor_fraction_given_retrieved",
    "context_utf8_bytes",
    "context_ms",
    "retrieval_ms",
)
META = (
    "dataset",
    "split",
    "modality",
    "method",
    "format",
    "strategy",
    "budget_utf8_bytes",
)


def _jsonl(path: Path) -> list[dict]:
    open_path = gzip.open if path.suffix == ".gz" else Path.open
    with open_path(path, mode="rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _write_gzip(path: Path, rows: Iterable[dict]) -> None:
    with (
        path.open("wb") as stream,
        gzip.GzipFile(fileobj=stream, mode="wb", filename="", mtime=0) as gz,
    ):
        for row in rows:
            gz.write(
                (
                    json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                ).encode()
            )


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _write_json(path: Path, data: dict) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def rank(args) -> None:
    """Кэшировать выдачи без эталонного MAN, модели, бренда и категории."""
    rows = _jsonl(args.bank)
    questions = {r["id"]: Query(r["question"]) for r in rows}
    if len(rows) != len(questions):
        raise ValueError("В открытом банке повторяются ID")
    out = []
    milliseconds = {}
    for method in args.methods:
        start = perf_counter()
        backend = RetrievalBackend.load(
            method,
            args.corpus_root,
            expanded_snapshot=args.expanded_snapshot,
            chunks=args.chunks,
            e5_index=args.e5_index,
            e5_model_dir=args.e5_model_dir,
        )
        if method == "e5":
            # Инициализация энкодера исключена из задержки отдельного запроса.
            backend.dense.encoder.model.eval()
        milliseconds[method] = (perf_counter() - start) * 1000
        for row in rows:
            query = questions[row["id"]]
            start = perf_counter()
            result = backend.search(query, top_k=10)
            latency = (perf_counter() - start) * 1000
            out.append(
                {
                    "id": row["id"],
                    "split": row["split"],
                    "modality": row["modality"],
                    "method": method,
                    "query": asdict(query),
                    "hits": [asdict(hit) for hit in result.hits],
                    "manual_ids": result.manual_ids,
                    "effective_scope": sorted(result.effective_scope),
                    "clarification": result.clarification,
                    "model_status": result.model_status,
                    "latency_ms": latency,
                }
            )
        print(f"{method}: {len(rows)} вопросов", flush=True)
        del backend
    _write_gzip(args.output / "open_rankings.jsonl.gz", out)
    _write_json(
        args.output / "open_rankings_manifest.json",
        {
            "query_scenario": "public_question_only",
            "methods": args.methods,
            "questions": len(questions),
            "top_k": 10,
            "initialization_ms": milliseconds,
            "bank_sha256": _sha256(args.bank),
            "chunks_sha256": _sha256(args.chunks),
            "corpus_pages_sha256": _sha256(args.corpus_root / "v2/corpus_pages.jsonl"),
            "e5_index_sha256": _sha256(args.e5_index) if "e5" in args.methods else None,
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
    )


def _gold_inputs() -> tuple[dict[str, GoldQuestion], list[dict]]:
    """Восстановить отдельный официальный Q3 из архивов частей 2 и 3."""
    dataset, answers = _approved_gold()
    gold = {row.q_id: row for row in _gold(dataset, answers, draft=False)}
    with GOLD_QUERIES.open(encoding="utf-8-sig", newline="") as stream:
        queries = {
            row["q_id"]: Query(row["q3"], row["brand"], row["category"])
            for row in csv.DictReader(stream)
        }
    lexical = {
        method: _predictions(
            ROOT / "reports/lexical_v3/query_results.jsonl.gz",
            method,
            "Final",
            "Q3",
            "pilot",
        )
        for method in ("bm25", "tfidf")
    }
    e5 = json.loads(DENSE_ARCHIVE.read_bytes())["models"]["e5"]["routed-bm25"]
    assert not e5["oracle"]
    runs = []
    for method, records in lexical.items():
        for row in records:
            runs.append(
                {
                    "id": row.q_id,
                    "split": "gold_v2",
                    "modality": "all",
                    "method": method,
                    "query": asdict(queries[row.q_id]),
                    "hits": [asdict(hit) for hit in row.hits[:10]],
                    "manual_ids": row.manuals,
                    "effective_scope": sorted(row.effective_scope)
                    if row.effective_scope is not None
                    else None,
                    "clarification": "",
                    "latency_ms": None,
                }
            )
    for qid, row in e5["rankings"].items():
        runs.append(
            {
                "id": qid,
                "split": "gold_v2",
                "modality": "all",
                "method": "e5",
                "query": asdict(queries[qid]),
                "hits": row["hits"][:10],
                "manual_ids": row["manuals"],
                "effective_scope": row["effective_scope"],
                "clarification": "",
                "latency_ms": None,
            }
        )
    return gold, runs


def _conditions(dataset: str, method: str):
    """План эксперимента ограничивает смену стратегии одним ретривером."""
    budgets = GOLD_BUDGETS if dataset == "gold_v2" else (OPEN_BUDGET,)
    for budget in budgets:
        for fmt in ("expanded", "compact"):
            yield fmt, "C1", budget
    if method == "bm25":
        for strategy in ("C2", "C3", "C4"):
            yield "compact", strategy, OPEN_BUDGET


def _anchor_norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _anchors(bank: dict) -> set[tuple[tuple[str, int], str]]:
    return {
        ((source["doc_id"], source["page_num"]), _anchor_norm(source["anchor"]))
        for group in bank.get("evidence_sets", ())
        for source in group
        if source.get("anchor") and _anchor_norm(source["anchor"])
    }


def _selected_anchors(context: ContextResult, anchors: set) -> set:
    collapsed = defaultdict(list)
    if context.citation_format == "fragments":
        for fragment in context.fragment_citations().values():
            collapsed[fragment.source.hit.key].append(_anchor_norm(fragment.text))
    else:
        for item in context.evidence:
            for source in item.sources:
                collapsed[source.hit.key].append(_anchor_norm(source.source_text))
    return {
        (page, anchor)
        for page, anchor in anchors
        if any(anchor in fragment for fragment in collapsed[page])
    }


def _anchor_coverage(context: ContextResult, bank: dict, retrieved: set) -> tuple:
    anchors = _anchors(bank)
    if not anchors:
        return None, None, 0, 0
    matched = _selected_anchors(context, anchors)
    reachable = sum(page in retrieved for page, _ in anchors)
    return (
        len(matched) / len(anchors),
        sum(page in retrieved for page, _ in matched) / reachable
        if reachable
        else None,
        len(anchors),
        len(matched),
    )


def _complete_anchor_groups(context: ContextResult, bank: dict) -> tuple[int, int]:
    groups = [
        _anchors({"evidence_sets": [group]})
        for group in bank.get("evidence_sets", ())
        if group and all(_anchor_norm(source.get("anchor") or "") for source in group)
    ]
    matched = _selected_anchors(context, set().union(*groups))
    return len(groups), sum(group <= matched for group in groups)


def _aggregate(rows: Sequence[dict]) -> list[dict]:
    """Макрооценки со своим знаменателем для каждой метрики и подвыборки."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in META)].append(row)
        if row["modality"] != "all":
            key = tuple(row[k] if k != "modality" else "all" for k in META)
            grouped[key].append(row)
    result = []
    for base, items in sorted(
        grouped.items(), key=lambda pair: tuple(str(v) for v in pair[0])
    ):
        entry = {**dict(zip(META, base, strict=True)), "n_questions": len(items)}
        for key in COLUMNS:
            values = [r[key] for r in items if r[key] is not None]
            aggregate = median if key.endswith("_ms") else mean
            entry[key] = aggregate(values) if values else None
            entry[f"n_{key}"] = len(values)
        result.append(entry)
    return result


def _metrics(reference, context_hits, retrieved_hits, row, dataset, caption):
    """Использовать общий scorer и раздельные поля для подтверждённых и черновых данных."""
    runs = RankedRun(
        row["id"],
        tuple(context_hits),
        tuple(row["manual_ids"]) if row["manual_ids"] is not None else None,
        frozenset(row["effective_scope"])
        if row["effective_scope"] is not None
        else None,
    )
    values = score(runs, reference)
    deemed = {
        j.key
        for j in reference.judgments
        if j.status == "confirmed" and j.grade >= reference.minimum_relevance
    }
    retrieved = set(unique_pages(retrieved_hits))
    selected = set(unique_pages(context_hits))
    reachable = deemed & retrieved
    observed = values["complete_evidence_10"]
    return {
        "dataset": dataset,
        "id": row["id"],
        "split": row["split"],
        "modality": row["modality"],
        "method": row["method"],
        "evidence_scope": caption,
        "confirmed_recall_5": values["page_recall_5"],
        "confirmed_recall_10": values["page_recall_10"],
        "confirmed_cer_10": observed if dataset == "gold_v2" else None,
        "draft_sufficiency_10": observed
        if caption == "draft_sufficient_sets"
        else None,
        "matched_scope": values["doc_available"],
        "lost_positive_page_fraction": len(reachable - selected) / len(reachable)
        if reachable
        else None,
        "lost_top10_page_fraction": len(retrieved - selected) / len(retrieved)
        if retrieved
        else None,
        "context_utf8_bytes": None,
        "context_ms": None,
        "retrieval_ms": row["latency_ms"],
        "literal_anchor_fraction": None,
        "literal_anchor_fraction_given_retrieved": None,
    }


def _score_set(builder, runs, references, banks, dataset, *, context: bool):
    for row in runs:
        qid = row["id"]
        raw_hits = tuple(RankedHit(**hit) for hit in row["hits"])
        gold, caption, reasons = references[qid]
        target = banks.get(qid, {}).get("coverage_doc_id")
        scope = row["effective_scope"]
        in_scope = target in scope if target and scope is not None else None
        record = _metrics(gold, raw_hits, raw_hits, row, dataset, caption)
        yield {
            **record,
            "bank_target_man_in_scope": in_scope,
            "format": "retrieval",
            "strategy": "none",
            "budget_utf8_bytes": 0,
            "pages": unique_pages(raw_hits),
            "null_reasons": reasons,
        }
        if not context:
            continue
        for fmt, strategy, budget in _conditions(dataset, row["method"]):
            started = perf_counter()
            result = builder.build(
                Query(**row["query"]),
                raw_hits,
                token_budget=budget,
                method=row["method"],
                clarification=row["clarification"] or None,
                citation_format=fmt,
                strategy=strategy,
            )
            elapsed = (perf_counter() - started) * 1000
            context_hits = [
                source.hit for item in result.evidence for source in item.sources
            ]
            values = _metrics(gold, context_hits, raw_hits, row, dataset, caption)
            anchor, anchor_conditional, total, matched = _anchor_coverage(
                result,
                banks.get(qid, {}),
                set(unique_pages(raw_hits)),
            )
            yield {
                **values,
                "bank_target_man_in_scope": in_scope,
                "format": fmt,
                "strategy": strategy,
                "budget_utf8_bytes": budget,
                "pages": unique_pages(context_hits),
                "limits": result.limits,
                "null_reasons": reasons,
                "chunk_ids": [hit.chunk_id for hit in context_hits],
                "literal_anchor_fraction": anchor,
                "literal_anchor_fraction_given_retrieved": anchor_conditional,
                "literal_anchor_count": total,
                "literal_anchor_matched": matched,
                "context_utf8_bytes": len(result.text.encode("utf-8")),
                "context_ms": elapsed,
            }


def measure(args) -> None:
    """Применить Gold после поиска и сравнить стратегии на тех же физических рангах."""
    from yearproj.evaluation.pilot_evaluation import (
        adapt_bank_row,
        load_gold_v2_overlay,
    )

    rows = {row["id"]: row for row in _jsonl(args.bank)}
    overlays = load_gold_v2_overlay(args.overlay)
    references = {}
    for qid, row in rows.items():
        adapted = adapt_bank_row(
            row, approved=overlays.get(qid), allow_preliminary=True
        )
        references[qid] = (
            adapted.gold,
            adapted.evidence_scope,
            dict(adapted.null_reasons),
        )
    open_rankings = _jsonl(args.rankings)
    for method in {row["method"] for row in open_rankings}:
        ids = [row["id"] for row in open_rankings if row["method"] == method]
        if len(ids) != len(rows) or set(ids) != rows.keys():
            raise ValueError(f"{method}: кэш поиска не покрывает открытый банк")
    for row in open_rankings:
        query = Query(**row["query"])
        if query != Query(rows[row["id"]]["question"]):
            raise ValueError("Открытый банк должен использовать только видимый вопрос")
    gold, gold_archives = _gold_inputs()
    builder = (
        ContextBuilder.from_export(args.chunks, data=args.corpus_root)
        if not args.retrieval_only
        else None
    )

    measurements = []
    for dataset, rankings, refs, banks in (
        ("public_development_validation", open_rankings, references, rows),
        (
            "gold_v2",
            gold_archives,
            {qid: (g, "approved_gold_v2", {}) for qid, g in gold.items()},
            {},
        ),
    ):
        measurements.extend(
            _score_set(
                builder, rankings, refs, banks, dataset, context=not args.retrieval_only
            )
        )
        print(f"{dataset}: {len(rankings)} исходных выдач", flush=True)
    _write_gzip(args.output / "per_question.jsonl.gz", measurements)
    summary = _aggregate(measurements)
    with (args.output / "summary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(summary[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(summary)
    _write_json(
        args.output / "study_manifest.json",
        {
            "bank_sha256": _sha256(args.bank),
            "overlay_sha256": _sha256(args.overlay),
            "chunks_sha256": _sha256(args.chunks),
            "open_rankings_sha256": _sha256(args.rankings),
            "pr16_published_sha256_uncompressed": "18fb62a094e85d93e26ff956397ef905f90f4a41d7ded3d8921961ace0ceca5f",
            "context_budget_unit": "utf8_bytes",
            "public_query_scenario": "question_only_without_external_model_fields",
            "gold_query_scenario": "archived_Q3_with_benchmark_brand_and_category",
            "open_context_budgets": [OPEN_BUDGET],
            "gold_context_budgets": GOLD_BUDGETS,
            "latency_aggregate": "median",
            "questions_by_split": {
                s: sum(row["split"] == s for row in rows.values())
                for s in ("development", "validation")
            },
            "python": platform.python_version(),
        },
    )


def tokenizer_study(args) -> None:
    """Проверить оба формата при одинаковом токен-бюджете полного входа Qwen."""
    from yearproj.generation.rag_generation import LlamaCppGenerator
    from yearproj.generation.rag_prompt import FRAGMENT_PROMPTS, messages
    from yearproj.pipeline.rag_pipeline import RESPONSE_SCHEMA

    model = LlamaCppGenerator(args.url, args.model_id, schema=RESPONSE_SCHEMA)
    builder = ContextBuilder.from_export(args.chunks, data=args.corpus_root)
    gold, gold_runs = _gold_inputs()
    bank = {row["id"]: row for row in _jsonl(args.bank)}
    open_runs = [row for row in _jsonl(args.rankings) if row["method"] == "bm25"]
    # Отбор по метаданным банка, без доступа к результатам сравнения C1/C3.
    selected, with_anchor = {}, {}
    for row in sorted(open_runs, key=lambda record: record["id"]):
        key = row["split"], row["modality"]
        selected.setdefault(key, row)
        if _anchors(bank[row["id"]]):
            with_anchor.setdefault(key, row)
    sources = [("gold_v2", row) for row in gold_runs if row["method"] == "bm25"]
    cases = {row["id"]: row for row in (*selected.values(), *with_anchor.values())}
    sources.extend(("public_development_validation", row) for row in cases.values())
    max_prompt = args.context_window - args.reserved_output
    if max_prompt <= 0 or args.reserved_output <= 0:
        raise ValueError("Окно должно включать положительный резерв ответа")
    fragment_study = args.prompt in FRAGMENT_PROMPTS
    if fragment_study != (args.formats == ["fragments"]):
        raise ValueError("Для fragment-промптов нужен только формат fragments")
    results = []
    for dataset, row in sources:
        qid = row["id"]
        query = Query(**row["query"])
        hits = tuple(RankedHit(**hit) for hit in row["hits"])
        scope = "a18fa9" if fragment_study else "a18fa9da2d46"

        @lru_cache(maxsize=256)
        def count(
            context: str,
            prompt: str = args.prompt,
            *,
            repair: bool = False,
            query=query,
            clarification=row["clarification"],
        ) -> int:
            result = model.count_messages(
                *messages(
                    query,
                    context,
                    prompt,
                    repair=repair,
                    routing_clarification=clarification,
                )
            )
            if result is None:
                raise RuntimeError("Локальный токенизатор не вернул точный счётчик")
            return result

        def budget_count(context: str) -> int:
            if not fragment_study:
                return count(context)
            return max(
                count(context, prompt, repair=repair)
                for prompt in FRAGMENT_PROMPTS
                for repair in (False, True)
            )

        prompt_floor = budget_count("")
        if prompt_floor > max_prompt:
            raise ValueError("Системная обёртка не помещается в окно")
        for fmt, strategy in (
            (fmt, strategy) for strategy in args.strategies for fmt in args.formats
        ):
            started = perf_counter()
            outcome = builder.build(
                query,
                hits,
                token_budget=max_prompt,
                tokenizer=budget_count,
                method="bm25",
                clarification=row["clarification"] or None,
                citation_format=fmt,
                strategy=strategy,
                reference_scope=scope,
            )
            context_ms = (perf_counter() - started) * 1000
            context_hits = [s.hit for item in outcome.evidence for s in item.sources]
            expanded = render_context(
                outcome.evidence, citation_format="expanded", reference_scope=scope
            )
            compact = render_context(
                outcome.evidence, citation_format="compact", reference_scope=scope
            )
            page_score = None
            if dataset == "gold_v2":
                reference = gold[qid]
                page_score = score(RankedRun(qid, tuple(context_hits)), reference)
            anchor, reachable_anchor, expected_anchors, selected_anchors = (
                _anchor_coverage(outcome, bank.get(qid, {}), set(unique_pages(hits)))
            )
            group_total, group_selected = _complete_anchor_groups(
                outcome, bank.get(qid, {})
            )
            ranked_pages = set(unique_pages(hits))
            results.append(
                {
                    "dataset": dataset,
                    "split": row["split"],
                    "id": qid,
                    "modality": row["modality"],
                    "format": fmt,
                    "strategy": strategy,
                    "method": "bm25",
                    "prompt_tokens": count(outcome.text),
                    "budgeted_prompt_tokens": budget_count(outcome.text),
                    "system_question_tokens": prompt_floor,
                    "expanded_same_evidence_tokens": count(expanded),
                    "compact_same_evidence_tokens": count(compact),
                    "expanded_same_evidence_bytes": len(expanded.encode("utf-8")),
                    "compact_same_evidence_bytes": len(compact.encode("utf-8")),
                    "pages": unique_pages(context_hits),
                    "ranked_pages": len(ranked_pages),
                    "retained_ranked_pages": len(
                        ranked_pages & set(unique_pages(context_hits))
                    ),
                    "fully_anchored_groups": group_total,
                    "retained_fully_anchored_groups": group_selected,
                    "anchor_availability": anchor,
                    "anchor_retention_from_ranked_pages": reachable_anchor,
                    "expected_anchors": expected_anchors,
                    "selected_anchors": selected_anchors,
                    "confirmed_recall_10": page_score["page_recall_10"]
                    if page_score
                    else None,
                    "confirmed_cer_10": page_score["complete_evidence_10"]
                    if page_score
                    else None,
                    "context_ms": context_ms,
                }
            )
        print(f"точные токены: {qid}", flush=True)
    _write_json(
        args.output / "token_budget_study.json",
        {
            "model": args.model_id,
            "context_window": args.context_window,
            "reserved_output_tokens": args.reserved_output,
            "max_prompt_tokens": max_prompt,
            "prompt": args.prompt,
            "rankings_sha256": _sha256(args.rankings),
            "chunks_sha256": _sha256(args.chunks),
            "case_selector": (
                "all Gold v2 BM25 Q3; first public BM25 ID per split and modality; "
                "add first public BM25 ID with a text anchor per split and modality when available"
            ),
            "count_method": "llama.cpp /v1/chat/completions/input_tokens (chat template and tokenizer)",
            "results": results,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, default=BANK)
    parser.add_argument("--corpus-root", type=Path, default=ROOT / "data/jsons")
    parser.add_argument("--chunks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("rank", help="сохранить открытые ранги")
    run.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    run.add_argument("--expanded-snapshot", type=Path, required=True)
    run.add_argument(
        "--e5-index",
        type=Path,
        default=ROOT / "data/processed/corpus_page_embeddings_v2.npz",
    )
    run.add_argument("--e5-model-dir", type=Path)
    score_cmd = commands.add_parser(
        "measure", help="воспроизвести оценки и сравнить стратегии контекста"
    )
    score_cmd.add_argument("--rankings", type=Path, required=True)
    score_cmd.add_argument("--overlay", type=Path, default=OVERLAY)
    score_cmd.add_argument("--retrieval-only", action="store_true")
    tokens = commands.add_parser(
        "tokenizer", help="сравнить форматы по фактическим токенам"
    )
    tokens.add_argument("--rankings", type=Path, required=True)
    tokens.add_argument("--url", default="http://127.0.0.1:18081")
    tokens.add_argument("--model-id", default="qwen2.5-0.5b-instruct-q4_k_m")
    tokens.add_argument("--context-window", type=int, default=3072)
    tokens.add_argument("--reserved-output", type=int, default=512)
    tokens.add_argument(
        "--strategies", nargs="+", choices=("C1", "C3"), default=("C1",)
    )
    tokens.add_argument(
        "--formats",
        nargs="+",
        choices=("expanded", "compact", "fragments"),
        default=["expanded", "compact"],
    )
    tokens.add_argument(
        "--prompt",
        choices=get_args(PromptVersion),
        default="grounded-v1",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    {"rank": rank, "measure": measure, "tokenizer": tokenizer_study}[args.command](args)


if __name__ == "__main__":
    main()
