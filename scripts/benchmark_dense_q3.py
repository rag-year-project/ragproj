"""Выполнить сопоставимые прогоны Q3 на утверждённом Gold v2."""

import argparse
import csv
import json
import platform
from dataclasses import asdict, replace
from pathlib import Path
from statistics import median
from time import perf_counter

from evaluate_checkpoint3 import _gold, _predictions
from regrade_lexical_pilot import ROOT, _approved_gold, _write_csv
from run_dense_search import MODES

from yearproj.config import LEXICAL_CONFIG
from yearproj.evaluation.evaluation_pipeline import RankedRun, _coverage, evaluate
from yearproj.retrieval.dense_encoder import MODELS, SentenceEncoder
from yearproj.retrieval.dense_pipeline import (
    archived_bm25_plan,
    diagnostic_oracle,
    load_dense_corpus,
    retrieve,
)
from yearproj.retrieval.dense_retrieval import (
    DenseRetriever,
    EmbeddingIndex,
    sha256_file,
)
from yearproj.retrieval.lexical_preprocessing import TextFeatures
from yearproj.retrieval.retrieval_contract import RankedHit, unique_pages
from yearproj.retrieval.retrieval_v3_data import load_release
from yearproj.retrieval.staged_retrieval import (
    Query,
    SearchPlan,
    StagedRetriever,
    content_query,
)

TOP_K = 100  # Глубина архива PR №12. Основное сравнение ограничено @10.
METRICS = ("complete_evidence_10", "page_recall_1", "page_recall_5", "page_recall_10",
           "page_rr_10", "doc_hit_5", "doc_available")


class _TimedEncoder:
    """Замерить одно кодирование запроса отдельно от поиска по матрице."""

    def __init__(self, encoder):
        self.encoder = encoder
        self.spec = encoder.spec
        self.ms = 0.0

    def encode_query(self, text):
        """Вернуть исходный вектор, сохранив время кодирования."""
        start = perf_counter()
        vector = self.encoder.encode_query(text)
        self.ms = (perf_counter() - start) * 1000
        return vector


class _RankedQuery(DenseRetriever):
    """Переиспользовать ранги одного Q3 в режимах с общей оценкой cosine."""

    def __init__(self, dense, text, ranked):
        super().__init__(dense.index, dense.encoder)
        self.text = text
        self.ranked = ranked

    def search_pages(self, text, *, top_k=10, doc_id=None, allowed_docs=None):
        """Фильтрация глобального ранга сохраняет оценки и разрешение ничьих."""
        if text != self.text or doc_id is not None:
            raise ValueError("Кэш относится только к текущему запросу Q3")
        if allowed_docs is None:
            return self.ranked[:top_k]
        return [row for row in self.ranked if row.doc_id in allowed_docs][:top_k]


def _gold_scope(reference):
    """Получить эталонную область только для Oracle."""
    return reference.relevant_docs or frozenset(
        j.key[0] for j in reference.judgments
        if j.status == "confirmed" and j.grade >= reference.minimum_relevance
    )


def _report(runs, gold, timings, *, oracle=False):
    """Применить общий оценщик и вывести диагностику по группам доказательств."""
    report = evaluate(runs, gold, oracle=oracle)
    report["timing_p50_ms"] = {
        key: median(row[key] for row in timings.values()) for key in next(iter(timings.values()))
    }
    report["rankings"] = {}
    for run, reference in zip(runs, gold, strict=True):
        assert run.q_id == reference.q_id
        pages = set(unique_pages(run.hits)[:10])
        report["rankings"][run.q_id] = {
            "hits": [asdict(hit) for hit in run.hits],
            "manuals": run.manuals,
            "effective_scope": sorted(run.effective_scope),
            "timing_ms": timings[run.q_id],
            "groups_10": {group.component_id: _coverage(pages, (group,))
                          for group in reference.groups or () if group.required},
        }
    return report


def _dense(args, index, gold, queries, router, plan):
    """Сделать по одному полному вычислению cosine для каждого вопроса."""
    encoder = SentenceEncoder(index.spec, device=args.device, model_dir=args.model_dir,
                              offline=args.offline)
    start = perf_counter()
    encoder.model.eval()
    model_load_ms = (perf_counter() - start) * 1000
    timer = _TimedEncoder(encoder)
    dense = DenseRetriever(index, timer)
    modes = (*MODES, "oracle")
    runs = {mode: [] for mode in modes}
    times = {mode: {} for mode in modes}
    for reference in gold:
        qid = reference.q_id
        query = queries[qid]
        start = perf_counter()
        ranked = dense.search_pages(query.text, top_k=len(index.corpus.pages))
        shared_ms = (perf_counter() - start) * 1000
        cached = _RankedQuery(dense, query.text, ranked)
        for mode in modes:
            oracle = mode == "oracle"
            run = (diagnostic_oracle(cached, query, gold_docs=_gold_scope(reference), top_k=TOP_K)
                   if oracle else retrieve(cached, query, mode=mode, top_k=TOP_K,
                                           lexical=router, plan=plan))
            total = shared_ms + run.latency_ms
            runs[mode].append(RankedRun(qid, run.hits, run.manuals, run.effective_scope, total, oracle))
            times[mode][qid] = {"encode": timer.ms, "rank": total - timer.ms, "total": total}
    return model_load_ms, {mode: _report(runs[mode], gold, times[mode], oracle=mode == "oracle")
                           for mode in modes}


def _lexical(engine, family, selected, gold, queries):
    """Пересчитать только финал, глобальный контроль и Oracle на общих страницах."""
    archived = _predictions(ROOT / "reports/lexical_v3/query_results.jsonl.gz",
                            family, "Final", "Q3", "pilot")
    published = evaluate(archived, gold)["summary"]
    archive_keys = {run.q_id: unique_pages(run.hits)[:10] for run in archived}
    output = {}
    control = SearchPlan("maxp", "flat", restrict_context=False, limit_eligible=True)
    for mode, plan in (("global", control), ("two-stage", selected), ("oracle", control)):
        runs, timings = [], {}
        for reference in gold:
            qid = reference.q_id
            query = queries[qid]
            query = replace(query, text=content_query(query.text, query.brand, query.category))
            oracle = mode == "oracle"
            result = engine.search(query, plan, top_k=TOP_K,
                                   forced_scope=_gold_scope(reference) if oracle else None)
            hits = tuple(RankedHit(p.doc_id, p.page_num, p.score, p.page_id) for p in result.pages)
            elapsed = (result.stage1_ns + result.stage2_ns) / 1e6
            runs.append(RankedRun(qid, hits, None if oracle else tuple(m.doc_id for m in result.manuals),
                                  result.effective_page_scope, elapsed, oracle))
            timings[qid] = {"rank": elapsed, "total": elapsed}
        output[mode] = _report(runs, gold, timings, oracle=mode == "oracle")
        if mode == "two-stage":
            output[mode]["archived_final_summary"] = published
            output[mode]["changed_top10_vs_archived_final"] = [
                run.q_id for run in runs if unique_pages(run.hits)[:10] != archive_keys[run.q_id]
            ]
    return output


def main():
    """Оценить полный индекс одной модели, при необходимости пересчитать лексику."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus-root", "chunks", "index", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--expanded-snapshot", type=Path)
    parser.add_argument("--model", choices=tuple(MODELS), required=True)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--lexical-controls", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    corpus, eligible, digest = load_dense_corpus(args.corpus_root, args.chunks)
    pages = {(p.doc_id, p.page_num): p for p in corpus.pages}
    keys = frozenset((p.doc_id, p.page_num) for p in eligible)
    index = EmbeddingIndex.load(args.index, MODELS[args.model], pages, eligible=keys,
                                corpus_sha256=digest)
    dataset, answers = _approved_gold()
    gold = _gold(dataset, answers, draft=False)
    query_path = ROOT / "data/meta/lexical_v3/query_scenarios.csv"
    with query_path.open(encoding="utf-8-sig", newline="") as stream:
        queries = {r["q_id"]: Query(r["q3"], r["brand"], r["category"]) for r in csv.DictReader(stream)}
    if set(queries) != {reference.q_id for reference in gold} or any(not q.text.strip() for q in queries.values()):
        raise ValueError("Сценарии Q3 и утверждённый Gold должны покрывать один набор вопросов")
    release = load_release(args.corpus_root, expanded_snapshot=args.expanded_snapshot)
    release = replace(release, original=replace(release.original, pages=eligible))
    config = LEXICAL_CONFIG
    plan, analyzer, params = archived_bm25_plan(config)
    router = StagedRetriever(release, analyzer=analyzer, **params)
    model_load_ms, dense = _dense(args, index, gold, queries, router, plan)

    models = {args.model: dense}
    if args.lexical_controls:
        tfidf = json.loads(config.read_bytes())["selected"]["tfidf"]
        if tfidf["analyzer"] != "chars":
            raise ValueError("Изменилась финальная конфигурация TF-IDF")
        models["bm25"] = _lexical(router, "bm25", plan, gold, queries)
        engine = StagedRetriever(release, family="tfidf", analyzer=TextFeatures(ngrams="chars"),
                                 **tfidf["parameters"])
        models["tfidf"] = _lexical(engine, "tfidf", SearchPlan(**tfidf["plan"]), gold, queries)

    common = {"query_scenario": "Q3", "questions": len(gold), "gold_version": dataset["version"],
              "pages": len(eligible), "documents": len({p.doc_id for p in eligible}),
              "corpus_sha256": digest, "chunks_sha256": sha256_file(args.chunks),
              "query_sha256": sha256_file(query_path), "stored_top_k": TOP_K}
    output = {"metadata": common, "models": models,
              "dense": {"device": args.device, "platform": platform.platform(),
                        "spec": asdict(index.spec), "index_sha256": sha256_file(args.index),
                        "index_revision": None if index.historical_revision else index.spec.revision,
                        "model_load_ms": model_load_ms}}
    (args.output_dir / f"{args.model}_q3.json").write_text(
        json.dumps(output, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8",
    )
    rows = []
    for model, modes in models.items():
        for mode, result in modes.items():
            summary = result["summary"]
            rows.append({"model": model, "mode": mode, **{key: summary[key] for key in METRICS},
                         **{f"n_{key}": summary["denominators"][key] for key in METRICS},
                         **{f"p50_{key}_ms": result["timing_p50_ms"].get(key)
                            for key in ("encode", "rank", "total")}})
    _write_csv(args.output_dir / f"{args.model}_summary.csv", rows)


if __name__ == "__main__":
    main()
