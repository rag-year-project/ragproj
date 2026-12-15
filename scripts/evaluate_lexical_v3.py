"""Воспроизводимая диагностика Baseline v3 с разделением входа и разметки."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import pickle
import platform
import re
import resource
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns

from yearproj.evaluation.retrieval_benchmark import load_benchmark
from yearproj.retrieval.lexical_preprocessing import TextFeatures
from yearproj.retrieval.lexical_retrieval import tokenize
from yearproj.retrieval.retrieval_v3_data import (
    PageKey,
    Release,
    load_release,
    read_jsonl,
)
from yearproj.retrieval.staged_retrieval import (
    Query,
    SearchPlan,
    StagedResult,
    StagedRetriever,
    category_key,
    content_query,
)

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "data/meta/lexical_pilot/extended.csv"
CONTEXT = ROOT / "data/meta/lexical_v3/query_scenarios.csv"
PAGE_K = (1, 3, 5, 10, 20, 50, 100)
DOC_K = (1, 3, 5, 10)
CONTROL = SearchPlan("maxp", "flat", restrict_context=False, limit_eligible=False)
REVISIONS = {
    "v2": "ef2af5389d2722b6548490b78f82b7b5449c6736",
    "v2_1": "56cb851bcecef62b81d68443b8c160710ffbaf33",
    "v2_2": "932a0b4a86d086f2ef2f701b97e55a2e31259d82",
    "v2_3": "355525e0fe37bd85d476d6412ff35ebede70ccec",
}


def read_csv(path: Path) -> list[dict]:
    """Прочитать UTF-8 таблицу без нормализации текста вопросов."""
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def write_csv(path: Path, rows: list[dict]) -> None:
    """Записать таблицу с объединением полей по всем строкам."""
    if rows:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with path.open("w", newline="", encoding="utf-8") as dest:
            writer = csv.DictWriter(dest, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


@dataclass(frozen=True)
class Case:
    """Отдельные пользовательские данные и судейские поля одного вопроса."""

    sample: str
    q_id: str
    query: Query
    gold: frozenset[PageKey]
    expectation: str = "target_document"
    answer_type: str = ""


def pilot_cases(root: Path, release: Release, scenario: str, keep_markers: bool = False) -> list[Case]:
    """Подготовить Q0–Q4 и применить одинаковую политику для Q2/Q3."""
    rows = {row["q_id"]: row for row in read_csv(CONTEXT)}
    tags = {row["question_id"]: row["answer_tags"]
            for row in read_csv(root / "data/eda/questions_eda_snapshot.csv")}
    benchmark = load_benchmark(GOLD, release.original.documents)
    cases = []
    for question in benchmark.questions:
        row = rows[question.q_id]
        if row["q0"] != question.question or row["annotation_status"] != question.annotation_status:
            raise ValueError(f"Нарушена сохранность исторического эталона {question.q_id}")
        text = row[scenario.lower()]
        context = scenario in {"Q2", "Q3", "Q4"}
        brand, category = (row["brand"], row["category"]) if context else ("", "")
        if context and not keep_markers:
            text = content_query(text, brand, category)
        query = Query(text, brand, category, row["model"] if scenario == "Q4" else "")
        cases.append(Case("pilot", question.q_id, query, frozenset(question.relevant_pages or ()),
                          "target_document" if question.relevant_pages else "unverified",
                          tags.get(question.q_id, "")))
    return cases


def additional_cases(root: Path, release: Release) -> list[Case]:
    """Собрать holdout и пилот DeLonghi с отдельной судейской разметкой."""
    # Бренд/категория DeLonghi известны из постановки пилота для всех его запросов.
    de = root / "data/jsons/v2_2/delonghi_pilot"
    supplied = {row["query_id"]: row for row in read_jsonl(de / "queries.jsonl")}
    judgments = read_jsonl(de / "expected_results.jsonl")
    lookup = {(p.doc_id, p.page_num): p.page_id for p in release.original.pages}
    cases = []
    for expected in judgments:
        q_id, expectation = expected["query_id"], expected["expectation"]
        text = supplied[q_id]["query"]
        brand, category = "DeLonghi", "кофемашина"
        query = Query(content_query(text, brand, category), brand, category)
        pages = expected["supporting_pages"]
        if any(lookup.get((row["doc_id"], row["page_num"])) != row["page_id"] for row in pages):
            raise ValueError(f"Невалидная ссылка ожидаемой страницы {q_id}")
        gold = ((row["doc_id"], row["page_num"]) for row in pages if expectation != "needs_clarification")
        cases.append(Case("delonghi", q_id, query, frozenset(gold), expectation))
    holdout = load_benchmark(root / "data/meta/retrieval_v2_holdout.csv", release.original.documents)
    return [Case("holdout", q.q_id, Query(q.question), frozenset(q.relevant_pages or ()))
            for q in holdout.questions] + cases


def _metrics(pages: list[PageKey], manuals: list[str], case: Case, scope: frozenset[str],
             shortlisted: frozenset[str], release: Release) -> dict:
    """Оценить исторические страницы и документы отдельно с неполными суждениями."""
    gold = case.gold
    if not gold:
        return {}
    documents = {doc for doc, _ in gold}
    categories = {category_key(release.profiles[doc]["category"]) for doc in documents}
    brands = {release.profiles[doc]["brand"] for doc in documents}
    relevant_ranks = [i for i, key in enumerate(pages[:10], 1) if key in gold]
    doc_ranks = [i for i, doc in enumerate(manuals, 1) if doc in documents]
    return {
        **{f"page_recall_{k}": len(set(pages[:k]) & gold) / len(gold) for k in PAGE_K},
        **{f"known_precision_{k}": len(set(pages[:k]) & gold) / k for k in (1, 5, 10)},
        **{f"doc_hit_{k}": bool(documents.intersection(manuals[:k])) for k in DOC_K},
        **{f"doc_recall_{k}": len(documents.intersection(manuals[:k])) / len(documents) for k in DOC_K},
        "page_rr_10": 1 / relevant_ranks[0] if relevant_ranks else 0,
        "page_ap_10": sum(i / rank for i, rank in enumerate(relevant_ranks, 1)) / min(10, len(gold)),
        "page_hit_10": bool(relevant_ranks),
        "doc_rr_10": 1 / doc_ranks[0] if doc_ranks and doc_ranks[0] <= 10 else 0,
        "first_gold_doc_rank": doc_ranks[0] if doc_ranks else None,
        "scope_excluded_gold_doc_fraction": len(documents - scope) / len(documents),
        "stage1_excluded_gold_doc_fraction": len(documents - shortlisted) / len(documents),
        "stage1_miss": documents.isdisjoint(shortlisted),
        "stage2_miss": not relevant_ranks and not documents.isdisjoint(shortlisted),
        "full_miss": not relevant_ranks,
        "wrong_category_10": (mean(category_key(release.profiles[doc]["category"]) not in categories
                                   for doc, _ in pages[:10]) if pages else None),
        "wrong_brand_top1": release.profiles[manuals[0]]["brand"] not in brands if manuals else None,
        "wrong_manual_top1": manuals[0] not in documents if manuals else None,
    }


def _record(engine: StagedRetriever, result: StagedResult, case: Case, descriptors: dict) -> dict:
    """Собрать данные ранжирования, физические ключи и измерения по вопросу."""
    keys = [(hit.doc_id, hit.page_num) for hit in result.pages]
    docs = [hit.doc_id for hit in result.manuals]
    return {
        **descriptors, "sample": case.sample, "q_id": case.q_id, "query": asdict(case.query),
        "expectation": case.expectation, "answer_type": case.answer_type,
        "gold": sorted(case.gold), "scope": sorted(result.scope),
        "shortlist": sorted(result.shortlisted), "model_status": result.model_status,
        "exact_candidates": result.exact_candidates, "related_candidates": result.related_candidates,
        "expanded_terms": result.expanded_terms, "needs_clarification": bool(result.clarification),
        "clarification": result.clarification, "fallback": result.fallback,
        "manuals": [asdict(hit) for hit in result.manuals],
        "pages": [{"doc_id": hit.doc_id, "page_num": hit.page_num, "page_id": hit.page_id,
                   "raw_score": hit.score, "rank": hit.rank} for hit in result.pages],
        "stage1_ns": result.stage1_ns, "stage2_ns": result.stage2_ns,
        "metrics": _metrics(keys, docs, case, result.scope, result.shortlisted, engine.release),
    }


def _summary(records: list[dict]) -> dict:
    """Макроусреднить оценённые запросы и отдельно измерить все поиски."""
    judged = [record["metrics"] for record in records if record["metrics"]]
    metrics = {}
    for name in judged[0] if judged else ():
        values = [row[name] for row in judged if row[name] is not None]
        metrics[name] = mean(values) if values else None
    totals = sorted(r["stage1_ns"] + r["stage2_ns"] for r in records)
    count = len(records)
    return {
        "queries": count, "judged": len(judged), **metrics,
        "clarifications": sum(row["needs_clarification"] for row in records),
        "fallbacks": sum(row["fallback"] for row in records),
        **{f"returned_{k}": mean(min(len(r["pages"]), k) for r in records) for k in PAGE_K},
        "latency_p50_ms": median(totals) / 1e6,
        "latency_p95_ms": totals[math.ceil(0.95 * count) - 1] / 1e6,
        **{f"stage{i}_p{percent}_ms": (
            median(vals) if percent == 50 else vals[math.ceil(0.95 * count) - 1]
        ) / 1e6 for i in (1, 2) for vals in [sorted(r[f"stage{i}_ns"] for r in records)]
           for percent in (50, 95)},
    }


def augment(cases: list[Case], kind: str, originals: dict[str, Case]) -> list[Case]:
    """Детерминированно изменить запросы без доступа к эталонным страницам."""
    variants = {
        "rephrase": lambda q: originals[q.q_id].query.text,
        "typo": lambda q: re.sub(r"([а-яё])([а-яё])([а-яё]{3,})", r"\2\1\3", q.query.text, count=1, flags=re.I),
        "short": lambda q: re.sub(r"(?<=[.!?])\s+.*", "", q.query.text),
        "colloquial": lambda q: "Привет! Подскажите, пож-та: " + q.query.text,
    }
    replace_query = []
    for case in cases:
        query = case.query
        if kind in variants:
            query = replace(query, text=variants[kind](case))
        if kind in {"brandless", "joint"}:
            query = replace(query, brand="", text=content_query(query.text, query.brand, ""))
        if kind in {"modelless", "joint"}:
            text = re.sub(re.escape(query.model) + r"\.?\s*", "", query.text, count=1, flags=re.I)
            query = replace(query, model="", text=text)
        if kind == "joint":
            temp = replace(case, query=query)
            text = variants["short"](temp)
            query = replace(query, text=variants["colloquial"](
                replace(temp, query=replace(query, text=text))))
            query = replace(query, text=variants["typo"](replace(case, query=query)))
        replace_query.append(replace(case, query=query))
    return replace_query


def evaluate(inputs: Path, output: Path) -> None:
    """Провести контролируемые парные прогоны и зафиксировать выбор конфигураций."""
    output.mkdir(parents=True, exist_ok=True)
    release = load_release(inputs / "data/jsons")
    pilots = {f"Q{i}": pilot_cases(inputs, release, f"Q{i}") for i in range(5)}
    additional = additional_cases(inputs, release)
    baseline = read_csv(ROOT / "reports/lexical_v2/summary.csv")
    summaries, records, configs, performance, selected = [], [], {}, [], {}

    def run(engine: StagedRetriever, run_id: str, scenario: str, plan: SearchPlan,
            cases: list[Case], family: str, analyzer: str = "baseline", *,
            corpus: str = "v2", oracle: bool = False) -> dict:
        """Выполнить один сопоставимый запуск и сохранить все индивидуальные ранги."""
        descriptor = {"run": run_id, "scenario": scenario, "family": family,
                      "analyzer": analyzer, "corpus": corpus, "oracle": oracle}
        configs[f"{family}/{scenario}/{run_id}"] = {**descriptor, **asdict(plan)}
        batch = [
            _record(engine, engine.search(
                case.query, plan, forced_scope=frozenset(doc for doc, _ in case.gold)
                if oracle and case.gold else None,
            ), case, descriptor)
            for case in cases
        ]
        records.extend(batch)
        buckets = {"all": batch}
        if cases[0].sample == "delonghi":
            for expectation in ("target_document", "multiple_documents", "needs_clarification"):
                buckets[expectation] = [r for r in batch if r["expectation"] == expectation]
        if cases[0].sample == "pilot":
            for tag in sorted({case.answer_type for case in cases if case.answer_type}):
                buckets[tag] = [r for r in batch if r["answer_type"] == tag]
        for slice_name, rows in buckets.items():
            if rows:
                summaries.append({**descriptor, "sample": cases[0].sample,
                                  "slice": slice_name, **_summary(rows)})
        return _summary(batch)

    def build(family: str, label: str, analyzer=tokenize, **kwargs) -> StagedRetriever:
        """Построить индексы с замерами времени, RSS и размера численных структур."""
        start = perf_counter_ns()
        engine = StagedRetriever(release, family=family, analyzer=analyzer, **kwargs)
        elapsed = perf_counter_ns() - start
        model_arrays = []
        for index in (engine._page_index, *engine._manuals.values()):
            if index.engine is None:
                continue
            if family == "bm25":
                model_arrays.append(index.engine._index)
            else:
                model_arrays.append((index.engine._matrix, index.engine._vectorizer.vocabulary_,
                                     index.engine._vectorizer.idf_))
        performance.append({"family": family, "analyzer": label,
                            "parameters": kwargs, "build_ms": elapsed / 1e6,
                            "peak_process_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                            "serialized_numeric_index_bytes": len(pickle.dumps(model_arrays, protocol=5)),
                            "indexed_pages": engine.indexed_pages,
                            "indexed_documents": len({doc for (doc, num), terms
                                                      in engine._page_index.terms.items() if terms})})
        return engine

    for family in ("bm25", "tfidf"):
        print(f"Индексация и оценка {family}", flush=True)
        engine = build(family, "baseline")
        cases = pilots["Q3"]
        q3_keep = pilot_cases(inputs, release, "Q3", keep_markers=True)
        original = run(engine, "R00", "Q0", replace(CONTROL, legacy=True), pilots["Q0"], family)
        previous = next(row for row in baseline if row["sample"] == "pilot"
                        and row["run"] == "original_v2" and row["model"] == family)
        for k in (1, 5, 10):
            if not math.isclose(original[f"page_recall_{k}"], float(previous[f"recall_at_{k}"])):
                raise ValueError(f"R00 расходится с исторической метрикой {family}, @{k}")
        if not math.isclose(original["page_rr_10"], float(previous["mrr_at_10"])):
            raise ValueError(f"R00 расходится с исторической метрикой MRR {family}")
        run(engine, "R01", "Q3", CONTROL, q3_keep, family)
        run(engine, "R01.stripped", "Q3", CONTROL, cases, family)
        run(engine, "R01.84", "Q3", replace(CONTROL, limit_eligible=True), q3_keep, family)
        scoped = replace(CONTROL, restrict_context=True, limit_eligible=True)
        run(engine, "R02", "Q3", scoped, cases, family)
        run(engine, "R02.85", "Q3", replace(scoped, limit_eligible=False), cases, family)
        run(engine, "R02.markers", "Q3", scoped, q3_keep, family)

        alternatives = []
        for run_id, first, matrix in [
            ("R03", "full", ""), ("R04", "profile", ""), ("R05", "maxp", ""),
            ("R06", "topn", ""), ("R07", "combined", ""), ("R08", "profile", "simple"),
            ("R08.rare", "profile", "rare"), ("R18", "metadata", ""),
            ("R18.sections", "section_profile", ""),
        ]:
            plan = replace(scoped, first=first, matrix=matrix)
            result = run(engine, run_id, "Q3", plan, cases, family)
            alternatives.append(((result["doc_hit_5"], result["doc_rr_10"]), run_id, plan))
        _, stage1_id, first = max(alternatives, key=lambda option: option[0])
        choices = []
        for plan, name in [
            (replace(first, mode="hard", depth=n), f"R09.{n}") for n in (1, 3, 5, 10)
        ] + [(replace(first, mode="soft"), "R10")]:
            result = run(engine, name, "Q3", plan, cases, family)
            choices.append(((result["page_recall_10"], result["page_rr_10"]), name, plan))
        base_quality, stage2_id, architecture = max(choices, key=lambda option: option[0])
        options = [(base_quality, stage2_id, architecture)]
        for name, plan in (
            ("R13", replace(architecture, expand=True)), ("R14", replace(architecture, sections=True)),
            ("R14.split", replace(architecture, split=True)),
        ):
            result = run(engine, name, "Q3", plan, cases, family)
            options.append(((result["page_recall_10"], result["page_rr_10"]), name, plan))
        improved = [p for quality, _, p in options[1:] if quality > base_quality]
        combined = replace(architecture, **{
            field: any(getattr(plan, field) for plan in improved)
            for field in ("expand", "sections", "split")
        })
        result = run(engine, "R15", "Q3", combined, cases, family)
        options.append(((result["page_recall_10"], result["page_rr_10"]), "R15", combined))
        chosen_quality, chosen_id, chosen = max(options, key=lambda option: option[0])
        analyzer_name = "baseline"
        chosen_analyzer = tokenize
        chosen_parameters = {}
        finalist = engine

        # Морфология и составные токены сравниваются отдельно от выбора архитектуры.
        from pymorphy3 import MorphAnalyzer
        morphology = MorphAnalyzer()

        @lru_cache(maxsize=100_000)
        def lemma(word: str) -> str:
            """Взять первую словарную нормальную форму pymorphy3."""
            return morphology.parse(word)[0].normal_form

        for run_id, label, analyzer, parameters in (
            ("R11", "chars", TextFeatures(ngrams="chars"), {}),
            ("R12", "lemma", TextFeatures(morphology=lemma), {}),
            ("R12.compound", "compound", TextFeatures(fold_yo=True, technical=True, drop_stops=True), {}),
            ("R12.bigrams", "bigrams", TextFeatures(ngrams="bigrams"), {}),
            ("R19", "tuning", tokenize, {"k1": 1.2, "b": 0.5} if family == "bm25" else {"sublinear": True}),
        ):
            variant = build(family, label, analyzer, **parameters)
            result = run(variant, run_id, "Q3", chosen, cases, family, label)
            quality = result["page_recall_10"], result["page_rr_10"]
            if quality > chosen_quality:
                finalist, analyzer_name = variant, label
                chosen_quality, chosen_analyzer, chosen_parameters = quality, analyzer, parameters
            del variant
        selected[family] = {"stage1": stage1_id, "stage2": stage2_id, "configuration": chosen_id,
                            "plan": asdict(chosen), "analyzer": analyzer_name, "parameters": chosen_parameters}
        for scenario, batch in pilots.items():
            run(engine, "Final.flat", scenario, CONTROL, batch, family)
            run(finalist, "Final", scenario, chosen, batch, family, analyzer_name)
        for sample in ("holdout", "delonghi"):
            batch = [case for case in additional if case.sample == sample]
            run(engine, "Control", sample, CONTROL, batch, family)
            run(finalist, "Final", sample, chosen, batch, family, analyzer_name)
            if sample == "delonghi":
                for label, matrix in (("R04", ""), ("R08", "simple"), ("R08.rare", "rare")):
                    run(engine, label, sample, replace(scoped, first="profile", matrix=matrix),
                        batch, family)
        run(finalist, "R17.oracle", "Q3", replace(CONTROL, legacy=False), cases, family, analyzer_name, oracle=True)
        run(finalist, "R17.full", "Q4", chosen, pilots["Q4"], family, analyzer_name)
        compact = rank_signature(finalist, chosen, cases)
        fresh_rank = rank_signature(finalist, chosen, cases)
        if compact != fresh_rank:
            raise ValueError(f"Нестабильный повтор ранжирования {family}")
        selected[family]["repeat_rank_sha256"] = hashlib.sha256(repr(compact).encode()).hexdigest()

        originals = {case.q_id: case for case in pilots["Q2"]}
        for kind in ("typo", "rephrase", "short", "colloquial", "brandless", "modelless", "joint"):
            source = pilots["Q4"] if kind in {"modelless", "joint"} else cases
            run(finalist, f"Aug.{kind}", "Q4" if source is pilots["Q4"] else "Q3",
                chosen, augment(source, kind, originals), family, analyzer_name)
        run(finalist, "R16.v2", "Q3", chosen, cases, family, analyzer_name)
        del finalist, engine
        engine = build(family, analyzer_name + "-e7", chosen_analyzer, expanded=True,
                       **chosen_parameters)
        run(engine, "R16.e7", "Q3", chosen, cases, family, analyzer_name, corpus="v2.3")
        del engine

    _write_results(inputs, output, release, summaries, records, configs, performance, selected)


def rank_signature(engine: StagedRetriever, plan: SearchPlan, cases: list[Case]) -> list:
    """Повторить расчёт рангов с тем же индексом, без временных показателей."""
    values = []
    for case in cases:
        result = engine.search(case.query, plan)
        values.append(([m.doc_id for m in result.manuals],
                       [(hit.doc_id, hit.page_num) for hit in result.pages]))
    return values


def _write_results(inputs: Path, output: Path, release: Release, summaries: list[dict],
                   records: list[dict], configs: dict, performance: list[dict], selected: dict) -> None:
    """Сохранить агрегаты, полную трассировку и воспроизводимую конфигурацию."""
    write_csv(output / "summary.csv", summaries)
    trace = "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n"
    (output / "query_results.jsonl.gz").write_bytes(gzip.compress(trace.encode(), mtime=0))
    inputs_for_hash = [GOLD, CONTEXT, ROOT / "uv.lock",
                       inputs / "data/meta/retrieval_v2_holdout.csv",
                       inputs / "data/eda/questions_eda_snapshot.csv",
                       *sorted((inputs / "data/jsons").glob("*/SHA256SUMS")),
                       inputs / "data/jsons/v2_2/delonghi_pilot/SHA256SUMS"]
    provenance = {str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p.relative_to(inputs)):
                  hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs_for_hash}
    size = {doc: item.pages_count for doc, item in release.original.documents.items()}
    data = {"revisions": REVISIONS, "sha256": provenance, "selected": selected,
            "python": platform.python_version(), "platform": platform.platform(),
            "packages": {k: version(k) for k in ("rank-bm25", "scikit-learn", "pymorphy3", "numpy", "scipy")},
            "configs": configs, "performance": performance, "manual_physical_pages": size,
            "output_queries": len(records), "eligible_profiles": sum(p["eligible_for_index"]
                                                                        for p in release.profiles.values())}
    (output / "run.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    """Запустить матрицу экспериментов на отдельно извлечённых выпусках."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.inputs.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
