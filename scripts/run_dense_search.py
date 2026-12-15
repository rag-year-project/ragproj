"""Запустить рабочий dense-поиск или явную оценку Q3 на утверждённом Gold v2."""

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from evaluate_checkpoint3 import _gold
from regrade_lexical_pilot import ROOT, _approved_gold

from yearproj.config import LEXICAL_CONFIG
from yearproj.evaluation.evaluation_pipeline import RankedRun, evaluate
from yearproj.retrieval.dense_encoder import MODELS, SentenceEncoder
from yearproj.retrieval.dense_pipeline import (
    archived_bm25_plan,
    diagnostic_oracle,
    load_dense_corpus,
    retrieve,
)
from yearproj.retrieval.dense_retrieval import DenseRetriever, EmbeddingIndex
from yearproj.retrieval.retrieval_contract import evidence_records
from yearproj.retrieval.retrieval_v3_data import load_release
from yearproj.retrieval.staged_retrieval import Query, StagedRetriever, extract_query

MODES = ("global", "routed-bm25", "semantic-maxp")


def main() -> None:
    """Подготовить модель и индекс один раз за процесс, затем исполнить подкоманду."""
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("corpus-root", "chunks", "index"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--expanded-snapshot", type=Path)
    parser.add_argument("--model", required=True, choices=tuple(MODELS))
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--top-k", type=int, default=10)
    commands = parser.add_subparsers(dest="command", required=True)
    search = commands.add_parser("search", help="Рабочий запрос без эталона")
    search.add_argument("--mode", choices=MODES, required=True)
    search.add_argument("--question", required=True)
    for name in ("brand", "category", "device-model"):
        search.add_argument(f"--{name}", default="")
    search.add_argument("--with-evidence", action="store_true")
    evaluation = commands.add_parser("evaluate", help="Зафиксированный Q3, включая диагностику Oracle")
    evaluation.add_argument("--mode", choices=(*MODES, "oracle"), required=True)
    evaluation.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.top_k < 1 or (args.command == "evaluate" and args.top_k < 10):
        parser.error("для оценки Recall/CER@10 нужен top-k ≥ 10")

    corpus, eligible, digest = load_dense_corpus(args.corpus_root, args.chunks)
    pages = {(page.doc_id, page.page_num): page for page in corpus.pages}
    spec = MODELS[args.model]
    index = EmbeddingIndex.load(args.index, spec, pages,
                                eligible=frozenset((p.doc_id, p.page_num) for p in eligible),
                                corpus_sha256=digest)
    encoder = SentenceEncoder(spec, device=args.device, model_dir=args.model_dir, offline=args.offline)
    dense = DenseRetriever(index, encoder)
    lexical = plan = None
    if args.mode == "routed-bm25" or getattr(args, "with_evidence", False):
        release = load_release(args.corpus_root, expanded_snapshot=args.expanded_snapshot)
        plan, analyzer, params = archived_bm25_plan(LEXICAL_CONFIG)
        lexical = StagedRetriever(release, analyzer=analyzer, **params)
    if args.command == "search":
        context = extract_query(args.question, lexical.release) if lexical is not None else Query(args.question)
        query = Query(args.question, args.brand or context.brand, args.category or context.category,
                      args.device_model or context.model)
        run = retrieve(dense, query, mode=args.mode, top_k=args.top_k, lexical=lexical, plan=plan)
        result = asdict(run)
        result["effective_scope"] = sorted(run.effective_scope)
        if args.with_evidence:
            manifest_path = args.corpus_root / "v2/corpus_manifest.json"
            manifest = {row["doc_id"]: row for row in json.loads(manifest_path.read_bytes())}
            result["evidence"] = evidence_records(lexical, run.hits, manifest,
                                                  method=spec.model_id, corpus_revision=digest)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    dataset, answers = _approved_gold()
    gold = _gold(dataset, answers, draft=False)
    load_started = perf_counter()
    encoder.model.eval()
    model_load_ms = (perf_counter() - load_started) * 1000
    with (ROOT / "data/meta/lexical_v3/query_scenarios.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = {row["q_id"]: row for row in csv.DictReader(stream)}
    runs = []
    trace = {}
    # Выбираем вход Q3 отдельно от эталонов. Gold используется только при оценке и Oracle.
    references = {item.q_id: item for item in gold} if args.mode == "oracle" else {}
    for qid, row in rows.items():
        query = Query(row["q3"], row["brand"], row["category"])
        if args.mode == "oracle":
            reference = references[qid]
            docs = reference.relevant_docs or frozenset(
                judgment.key[0] for judgment in reference.judgments
                if judgment.status == "confirmed" and judgment.grade >= reference.minimum_relevance
            )
            run = diagnostic_oracle(dense, query, gold_docs=docs, top_k=args.top_k)
        else:
            run = retrieve(dense, query, mode=args.mode, top_k=args.top_k, lexical=lexical, plan=plan)
        trace[qid] = {"hits": [asdict(hit) for hit in run.hits], "manuals": run.manuals,
                      "effective_scope": sorted(run.effective_scope), "model_status": run.model_status,
                      "clarification": run.clarification, "latency_ms": run.latency_ms}
        runs.append(RankedRun(qid, run.hits, run.manuals, run.effective_scope,
                              run.latency_ms, args.mode == "oracle"))
    metadata_path = args.index.with_suffix(".json")
    index_stats = json.loads(metadata_path.read_bytes()) if metadata_path.is_file() else {}
    report = evaluate(runs, gold, oracle=args.mode == "oracle", index_stats=index_stats)
    report.update(model_id=spec.model_id, query_revision=spec.revision, query_scenario="Q3",
                  mode=args.mode, gold_version=dataset["version"], trace=trace,
                  model_load_ms=model_load_ms,
                  index_model_revision=None if index.historical_revision else spec.revision)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
