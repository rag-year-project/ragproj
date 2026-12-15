"""Парная оценка вариантов корпуса неизменным лексическим поиском.

Запускать отдельным Python из окружения зафиксированного lexical worktree.
В поисковый вызов передаётся только текст запроса.
"""

import argparse
import csv
import hashlib
import json
import os
import pickle
import random
import subprocess
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from math import fsum
from pathlib import Path
from statistics import median
from time import perf_counter_ns

LEXICAL_REVISION = "8828a9335b459976b0bc105b70f3d920fb895dd5"
BASE_SHA256 = {
    "manifest": "892cc1a2048b1366c47ec7bae88f0c1913fecaf065f8026c443ee68f980e0d15",
    "pages": "ea327511d47c8c72e64887f2888299367293af39da15a9f6f1a17b1ec69c8b73",
}
PILOT_SHA256 = {
    "primary": "71b8d144aa8afa0c24c0e8fab5321ec582cc1fd1d9bad05f861019cde8bb8e0c",
    "extended": "f5c6162f787cd9ab21fa3fc491b55853098bf2bc389001fa03049ed5e289720b",
    "holdout": "ff5498437205261407598c7d1d624d0eb6afa2339d763828de8550d33e456495",
}
CONFIGURATIONS = {
    "E0": [],
    "E1": ["semantic"],
    "E2": ["bilingual"],
    "E3": ["section"],
    "E4": ["semantic", "bilingual"],
    "E5": ["semantic", "section"],
    "E6": ["bilingual", "section"],
    "E7": ["semantic", "bilingual", "section"],
    "E8": ["feature"],
}
FROZEN_FIELDS = (
    "version",
    "parameters",
    "input_sha256",
    "lockfile_sha256",
    "evidence_sha256",
    "implementation_sha256",
)
TOP_K = 10
REPEATS = 3
SEED = 2307
BOOTSTRAP_SAMPLES = 10_000
SELECTION_RULE = (
    "Только holdout. Сохранить Recall@5, Recall@10 и MRR@10 обоих методов "
    "на уровне E0 или выше. Среди вариантов с положительным средним приростом "
    "Recall@5 выбрать наибольший прирост, далее меньше регрессий Recall@5, "
    "меньше байтов и меньший ID. При отсутствии прироста выбрать E0."
)


@dataclass(frozen=True)
class Query:
    q_id: str
    text: str
    gold: tuple[tuple[str, int], ...] | None
    status: str
    supporting_pages: tuple[tuple[str, int], ...] = ()
    nearby_doc_ids: tuple[str, ...] = ()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_build_releases(args, last, prior):
    if not args.freeze:
        return {}, {}
    expected_freeze = args.variants / "E8/release.json"
    if args.freeze != expected_freeze:
        raise ValueError(f"--freeze должен ссылаться на {expected_freeze}")
    frozen = json.loads(args.freeze.read_text(encoding="utf-8"))
    for scope, directory in (
        ("implementation_sha256", args.root / "src/yearproj/corpus"),
        ("input_sha256", args.root / "data/jsons"),
    ):
        for name, digest in frozen[scope].items():
            if file_sha(directory / name) != digest:
                raise ValueError(f"Изменён {scope}: {name}")
    lock = (args.root / "uv.lock").read_bytes().replace(b"\r\n", b"\n")
    if sha(lock) != frozen["lockfile_sha256"]:
        raise ValueError("Изменён uv.lock сборщика")
    releases, hashes = {}, {}
    for index in range(1, max(8, last) + 1):
        variant = f"E{index}"
        directory = args.variants / variant
        path = directory / "release.json"
        raw = path.read_bytes()
        release = json.loads(raw)
        base = prior["selected_for_e9"] if variant == "E9" else None
        required = set(
            CONFIGURATIONS[base] + ["feature"] if base else CONFIGURATIONS[variant]
        )
        actual = release["mechanisms"]
        if (
            release["configuration"] != variant
            or release["base_for_e9"] != base
            or len(actual) != len(required)
            or set(actual) != required
            or variant == "E9"
            and actual[-1] != "feature"
        ):
            raise ValueError(f"Неверная конфигурация {variant}")
        if (
            variant == "E9"
            and base != "E0"
            and actual[:-1] != releases[base]["mechanisms"]
        ):
            raise ValueError("E9 изменяет порядок механизмов базового варианта")
        if any(release[key] != frozen[key] for key in FROZEN_FIELDS):
            raise ValueError(
                f"Условия сборки {variant} отличаются от замороженных условий"
            )
        corpus_hashes = {
            "pages": file_sha(directory / "corpus_pages.jsonl"),
            "manifest": file_sha(directory / "corpus_manifest.json"),
        }
        if (
            corpus_hashes
            != {
                "pages": release["corpus_sha256"],
                "manifest": release["manifest_sha256"],
            }
            or corpus_hashes["manifest"] != BASE_SHA256["manifest"]
        ):
            raise ValueError(
                f"Фактические SHA-256 не совпадают с release.json {variant}"
            )
        release_hash = sha(raw)
        if (
            prior
            and variant != "E9"
            and (
                corpus_hashes != prior["corpus_hashes"][variant]
                or release_hash != prior["release_hashes"][variant]
            )
        ):
            raise ValueError(
                f"Замороженные артефакты {variant} изменились после development"
            )
        releases[variant] = release
        hashes[variant] = release_hash
    return releases, hashes


def quantile(values, p):
    ordered = sorted(values)
    location = p * (len(ordered) - 1)
    left = int(location)
    right = min(left + 1, len(ordered) - 1)
    return ordered[left] + (location - left) * (ordered[right] - ordered[left])


def bootstrap(deltas):
    if not deltas:
        return None
    rng = random.Random(SEED)
    n = len(deltas)
    resampled = [fsum(rng.choices(deltas, k=n)) / n for _ in range(BOOTSTRAP_SAMPLES)]
    return [quantile(resampled, 0.025), quantile(resampled, 0.975)]


def json_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write_json(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def git(lexical, *args):
    return subprocess.check_output(["git", "-C", str(lexical), *args])


def check_revision(lexical):
    actual = git(lexical, "rev-parse", "HEAD").decode().strip()
    tracked = git(lexical, "status", "--porcelain", "--untracked-files=no")
    extra_sources = git(lexical, "ls-files", "--others", "--exclude-standard", "src")
    if actual != LEXICAL_REVISION or tracked or extra_sources:
        raise ValueError(f"Требуется чистый поисковый worktree {LEXICAL_REVISION}")
    sys.path.insert(0, str(lexical / "src"))
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[name] = "1"


def datasets_for(args, corpus):
    from yearproj.retrieval_benchmark import load_benchmark

    holdout = args.root / "data/meta/retrieval_v2_holdout.csv"
    pilot_hashes = {}
    paths = {"holdout": holdout}
    if args.stage == "final":
        source_dir = args.output / "inputs"
        source_dir.mkdir(exist_ok=True)
        for name in ("primary", "extended"):
            raw = git(
                args.lexical,
                "show",
                f"{LEXICAL_REVISION}:data/meta/lexical_pilot/{name}.csv",
            )
            path = source_dir / f"{name}.csv"
            path.write_bytes(raw)
            paths[name] = path
    csv_sources = {
        name: load_benchmark(path, corpus.documents) for name, path in paths.items()
    }
    if "primary" in csv_sources:
        expanded = {row.q_id: row for row in csv_sources["extended"].questions}
        if any(
            expanded.get(row.q_id) != row for row in csv_sources["primary"].questions
        ):
            raise ValueError("Основной набор должен быть подмножеством расширенного")
    datasets = {}
    for name, source in csv_sources.items():
        if PILOT_SHA256[name] != source.sha256:
            raise ValueError(f"Несовпадение SHA-256 бенчмарка {name}")
        datasets[name] = [
            Query(q.q_id, q.question, q.relevant_pages, q.annotation_status)
            for q in source.questions
        ]
        pilot_hashes[name] = source.sha256
    if args.stage != "final":
        return datasets, pilot_hashes

    delonghi_path = args.root / "data/jsons/v2_2/delonghi_pilot"
    expectation_path = delonghi_path / "expected_results.jsonl"
    query_path = delonghi_path / "queries.jsonl"
    expected = {row["query_id"]: row for row in json_lines(expectation_path)}
    questions = json_lines(query_path)
    if set(expected) != {row["query_id"] for row in questions}:
        raise ValueError("Несовпадение идентификаторов исторического пилота De’Longhi")
    page_ids = {(p.doc_id, p.page_num): p.page_id for p in corpus.pages}
    pilot = []
    for row in questions:
        q_id = row["query_id"]
        entry = expected[q_id]
        support = tuple(
            (page["doc_id"], page["page_num"]) for page in entry["supporting_pages"]
        )
        for key, evidence in zip(support, entry["supporting_pages"], strict=True):
            if page_ids.get(key) != evidence["page_id"]:
                raise ValueError(f"Неизвестный ключ пилота De’Longhi {key}")
        status = entry["expectation"]
        if status not in {
            "target_document",
            "multiple_documents",
            "needs_clarification",
        }:
            raise ValueError(f"Неизвестный статус исторического пилота: {status}")
        gold = None if status == "needs_clarification" else support
        pilot.append(
            Query(
                q_id,
                row["query"],
                gold,
                status,
                support,
                tuple(entry["nearby_doc_ids"]),
            )
        )
    datasets["delonghi_no_model"] = [q for q in pilot if q.gold is not None]
    datasets["delonghi_similar"] = [
        q for q in pilot if q.status == "multiple_documents"
    ]
    datasets["delonghi_clarification"] = [q for q in pilot if q.gold is None]
    pilot_hashes.update(
        {
            "delonghi_expected": sha(expectation_path.read_bytes()),
            "delonghi_queries": sha(query_path.read_bytes()),
        }
    )
    return datasets, pilot_hashes


def load_variant(args, variant):
    from yearproj.corpus_loader import load_corpus

    directory = (
        args.variants / variant if variant != "E0" else args.root / "data/jsons/v2"
    )
    manifest, pages = (
        directory / name for name in ("corpus_manifest.json", "corpus_pages.jsonl")
    )
    corpus = load_corpus(manifest, pages)
    if corpus.report.sha256["manifest"] != BASE_SHA256["manifest"]:
        raise ValueError(f"Манифест {variant} отличается от v2")
    if variant == "E0" and corpus.report.sha256 != BASE_SHA256:
        raise ValueError("Байты E0 отличаются от зафиксированного v2")
    return corpus, pages.stat().st_size


def corpus_stats(base, candidate, tokenize):
    counts, doc_freq, added = Counter(), Counter(), Counter()
    suffix_terms = {}
    for old, new in zip(base.pages, candidate.pages, strict=True):
        if (old.doc_id, old.page_id, old.page_num) != (
            new.doc_id,
            new.page_id,
            new.page_num,
        ):
            raise ValueError("Изменены физические ключи или их порядок")
        if not new.text.startswith(old.text):
            raise ValueError(f"Изменён исходный текст {old.page_id}")
        if new.text != old.text:
            if not tokenize(old.text) or old.doc_id == "MAN-19":
                raise ValueError(f"Расширена исключённая страница {old.page_id}")
            suffix = new.text[len(old.text) :]
            if not suffix or not suffix[0].isspace():
                raise ValueError(
                    f"Поисковое дополнение должно быть отделено пробелом: {old.page_id}"
                )
            added.update(tokenize(suffix))
            suffix_terms[new.page_id] = sorted(set(tokenize(suffix)))
        tokens = tokenize(new.text)
        counts.update(tokens)
        doc_freq.update(set(tokens))
    indexed_pages = len(candidate.pages) - sum(
        not tokenize(p.text) for p in candidate.pages
    )
    return (
        {
            "changed_pages": len(suffix_terms),
            "indexed_pages": indexed_pages,
            "total_index_tokens": counts.total(),
            "mean_indexed_page_tokens": counts.total() / indexed_pages,
            "added_token_count": added.total(),
        },
        counts,
        doc_freq,
        suffix_terms,
    )


def measure_model(retriever, questions, tokenize, page_count):
    measurements = {}
    for text in dict.fromkeys(q.text for q in questions):
        initial = retriever.search(text, top_k=TOP_K)
        times = []
        for _ in range(REPEATS):
            start = perf_counter_ns()
            hits = retriever.search(text, top_k=TOP_K)
            times.append(perf_counter_ns() - start)
            if hits != initial:
                raise ValueError(
                    "Ретривер вернул разные ранжирования для одного запроса"
                )
        measurements[text] = {
            "query_ns": median(times),
            "hits": [
                {
                    "doc_id": hit.doc_id,
                    "page_num": hit.page_num,
                    "page_id": hit.page_id,
                    "rank": hit.rank,
                    "score": hit.score,
                    "page_tokens": len(tokenize(hit.text)),
                }
                for hit in hits
            ],
        }
    # Снимаем отдельный документный ряд после всех замеров задержки страниц.
    for text in dict.fromkeys(q.text for q in questions if q.supporting_pages):
        document_ids = dict.fromkeys(
            hit.doc_id for hit in retriever.search(text, top_k=page_count)
        )
        measurements[text]["top_documents"] = list(document_ids)[:TOP_K]
    return measurements


def evaluate_set(questions, measurements, language, suffix_terms, tokenize):
    from yearproj.retrieval_metrics import aggregate_metrics, evaluate_question

    metrics, document_metrics, rows = [], [], []
    all_languages = Counter()
    page_locator = any(q.supporting_pages for q in questions)
    for q in questions:
        measurement = measurements[q.text]
        hits = measurement["hits"]
        ranking = [(h["doc_id"], h["page_num"]) for h in hits]
        result = evaluate_question(ranking, q.gold)
        metrics.append(result)
        ranked_details = []
        terms = set(tokenize(q.text))
        gold_docs = {doc_id for doc_id, _ in (q.gold or ())}
        top_documents = measurement.get("top_documents", []) if page_locator else []
        # Переиспользуем метрику Recall/MRR на уникальных ключах документов.
        doc_result = (
            evaluate_question(
                ((doc_id, 1) for doc_id in top_documents),
                ((doc_id, 1) for doc_id in gold_docs),
            )
            if page_locator
            else None
        )
        document_metrics.append(doc_result)
        for hit, key in zip(hits, ranking, strict=True):
            page_id = hit["page_id"]
            lang = language[page_id]
            all_languages[lang] += 1
            ranked_details.append(
                {
                    **hit,
                    "page_language": lang,
                    "known_relevant_page": key in q.gold if q.gold else None,
                    "query_terms_in_addendum": sorted(
                        terms.intersection(suffix_terms.get(page_id, ()))
                    ),
                }
            )
        rows.append(
            {
                "q_id": q.q_id,
                "question": q.text,
                "annotation_status": q.status,
                "gold": q.gold,
                "supporting_pages": q.supporting_pages,
                "nearby_doc_ids": q.nearby_doc_ids,
                "query_ns": measurement["query_ns"],
                "metrics": asdict(result) if result is not None else None,
                "document_metrics": asdict(doc_result)
                if doc_result is not None
                else None,
                "top_documents": top_documents,
                "wrong_top_document": bool(hits and hits[0]["doc_id"] not in gold_docs)
                if gold_docs
                else None,
                "no_top_document": not hits if gold_docs else None,
                "nearby_top_document": bool(
                    hits and hits[0]["doc_id"] in q.nearby_doc_ids
                ),
                "hits": ranked_details,
            }
        )
    eligible = [m for m in metrics if m is not None]
    document_eligible = [m for m in document_metrics if m is not None]
    ns = [row["query_ns"] for row in rows]
    document_summary = asdict(aggregate_metrics(document_metrics))
    summary = {
        **asdict(aggregate_metrics(metrics)),
        "page_metric_scope": "known_supporting_page_locators"
        if page_locator
        else "confirmed_page_gold",
        **{
            f"document_{key}": val if page_locator else None
            for key, val in document_summary.items()
        },
        "document_full_misses": sum(m.recall_at_10 == 0 for m in document_eligible)
        if document_eligible
        else None,
        "hit_at_5": fsum(m.recall_at_5 > 0 for m in eligible) / len(eligible)
        if eligible
        else None,
        "hit_at_10": fsum(m.recall_at_10 > 0 for m in eligible) / len(eligible)
        if eligible
        else None,
        "full_misses": sum(m.recall_at_10 == 0 for m in eligible) if eligible else None,
        "wrong_top_document": sum(row["wrong_top_document"] is True for row in rows)
        if eligible
        else None,
        "no_top_document": sum(row["no_top_document"] is True for row in rows)
        if eligible
        else None,
        "nearby_top_document": sum(row["nearby_top_document"] for row in rows),
        "median_query_ns": median(ns),
        "p95_query_ns": quantile(ns, 0.95),
        "top_10_page_languages": dict(sorted(all_languages.items())),
    }
    return {"summary": summary, "queries": rows}


def run_models(corpus, datasets, language, suffix_terms):
    from yearproj.lexical_retrieval import BM25Retriever, tokenize
    from yearproj.retrieval_evaluation import _BM25_PARAMETERS
    from yearproj.tfidf_retrieval import TfidfRetriever

    queries = [query for group in datasets.values() for query in group]
    models = {}
    for name, cls, parameters in (
        ("bm25", BM25Retriever, _BM25_PARAMETERS),
        ("tfidf", TfidfRetriever, {}),
    ):
        start = perf_counter_ns()
        retriever = cls(corpus.pages, **parameters)
        elapsed = perf_counter_ns() - start
        payload = (
            retriever._index
            if name == "bm25"
            else (retriever._vectorizer, retriever._matrix)
        )
        index_bytes = len(pickle.dumps(payload, protocol=5))
        measurements = measure_model(retriever, queries, tokenize, len(corpus.pages))
        models[name] = {
            "index_build_ns": elapsed,
            "index_payload_pickle5_bytes": index_bytes,
            "indexed_pages": len(corpus.pages) - retriever.excluded_page_count,
            "parameters": (
                parameters
                if name == "bm25"
                else {
                    "ngram_range": [1, 1],
                    "min_df": 1,
                    "smooth_idf": True,
                    "sublinear_tf": False,
                    "norm": "l2",
                }
            ),
            "datasets": {
                key: evaluate_set(group, measurements, language, suffix_terms, tokenize)
                for key, group in datasets.items()
            },
        }
    return models


def compare(current, previous):
    assert current["gold"] == previous["gold"]
    before, after = previous["metrics"], current["metrics"]
    delta = after["recall_at_5"] - before["recall_at_5"] if before is not None else None
    prior_ranks = {h["page_id"]: h["rank"] for h in previous["hits"]}
    ranks = {h["page_id"]: h["rank"] for h in current["hits"]}
    old = {h["page_id"]: h for h in previous["hits"]}
    new = {h["page_id"]: h for h in current["hits"]}
    changes = []
    for page_id in dict.fromkeys([*ranks, *prior_ranks]):
        if prior_ranks.get(page_id) != ranks.get(page_id):
            hit = new.get(page_id) or old[page_id]
            changes.append(
                {
                    "page_id": page_id,
                    "before_rank": prior_ranks.get(page_id),
                    "after_rank": ranks.get(page_id),
                    "known_relevant_page": hit["known_relevant_page"],
                    "query_terms_in_addendum": hit["query_terms_in_addendum"]
                    if page_id in ranks
                    else [],
                }
            )
    return delta, changes


def compare_variants(variants):
    baseline = variants["E0"]
    for variant in variants.values():
        for name, model in variant["models"].items():
            for group, result in model["datasets"].items():
                reference = baseline["models"][name]["datasets"][group]
                deltas = []
                for current, prior in zip(
                    result["queries"], reference["queries"], strict=True
                ):
                    if current["q_id"] != prior["q_id"]:
                        raise ValueError("Непарные запросы")
                    delta, ranking = compare(current, prior)
                    current["delta_recall_at_5_vs_e0"] = delta
                    current["changed_ranks_vs_e0"] = ranking
                    if delta is not None:
                        deltas.append(delta)
                base = reference["summary"]["recall_at_5"]
                absolute = fsum(deltas) / len(deltas) if deltas else None
                result["summary"].update(
                    {
                        "delta_recall_at_5_vs_e0": absolute,
                        "relative_recall_at_5_vs_e0": absolute / base if base else None,
                        "paired_bootstrap95_recall_at_5_vs_e0": bootstrap(deltas),
                        "improved_recall_at_5_queries": sum(x > 0 for x in deltas),
                        "regressed_recall_at_5_queries": sum(x < 0 for x in deltas),
                    }
                )


def choose_on_development(variants):
    def summaries(variant):
        return [
            model["datasets"]["holdout"]["summary"]
            for model in variants[variant]["models"].values()
        ]

    baseline = summaries("E0")
    candidates = []
    for variant in (f"E{i}" for i in range(1, 8)):
        current = summaries(variant)
        meets_guardrails = all(
            actual[metric] >= previous[metric]
            for actual, previous in zip(current, baseline, strict=True)
            for metric in ("recall_at_5", "recall_at_10", "mrr_at_10")
        )
        gain = fsum(s["delta_recall_at_5_vs_e0"] for s in current) / len(current)
        if meets_guardrails and gain > 0:
            regressions = sum(s["regressed_recall_at_5_queries"] for s in current)
            candidates.append(
                (-gain, regressions, variants[variant]["corpus_bytes"], variant)
            )
    return min(candidates)[-1] if candidates else "E0"


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save_reports(output, comparison):
    ablation, queries = [], []
    for variant, run in comparison["variants"].items():
        for model, quality in run["models"].items():
            for dataset, result in quality["datasets"].items():
                keys = {"variant": variant, "model": model, "dataset": dataset}
                summary = result["summary"].copy()
                ci = summary.pop("paired_bootstrap95_recall_at_5_vs_e0")
                summary["top_10_page_languages"] = json.dumps(
                    summary["top_10_page_languages"]
                )
                ablation.append(
                    {
                        **keys,
                        **summary,
                        "paired_ci95_low": ci[0] if ci else None,
                        "paired_ci95_high": ci[1] if ci else None,
                        "index_build_ns": quality["index_build_ns"],
                        "index_payload_pickle5_bytes": quality[
                            "index_payload_pickle5_bytes"
                        ],
                        "corpus_bytes": run["corpus_bytes"],
                        "corpus_delta_bytes": run["corpus_delta_bytes"],
                        "mean_indexed_page_tokens": run["corpus_stats"][
                            "mean_indexed_page_tokens"
                        ],
                    }
                )
                for row in result["queries"]:
                    queries.append(
                        {
                            **keys,
                            "q_id": row["q_id"],
                            "question": row["question"],
                            "annotation_status": row["annotation_status"],
                            **dict.fromkeys(
                                (
                                    "recall_at_1",
                                    "recall_at_5",
                                    "recall_at_10",
                                    "reciprocal_rank_at_10",
                                )
                            ),
                            **(row["metrics"] or {}),
                            **{
                                f"document_{key}": (row["document_metrics"] or {}).get(
                                    key
                                )
                                for key in (
                                    "recall_at_1",
                                    "recall_at_5",
                                    "recall_at_10",
                                    "reciprocal_rank_at_10",
                                )
                            },
                            "delta_recall_at_5_vs_e0": row["delta_recall_at_5_vs_e0"],
                            "wrong_top_document": row["wrong_top_document"],
                            "nearby_top_document": row["nearby_top_document"],
                            "gold": json.dumps(row["gold"]),
                            "top_documents": json.dumps(row["top_documents"]),
                            "top_10": json.dumps(
                                row["hits"], ensure_ascii=False, separators=(",", ":")
                            ),
                            "changed_ranks_vs_e0": json.dumps(
                                row["changed_ranks_vs_e0"],
                                ensure_ascii=False,
                                separators=(",", ":"),
                            ),
                        }
                    )
    write_csv(output / "ablation_results.csv", ablation)
    write_csv(output / "query_comparison.csv", queries)


def run(args):
    check_revision(args.lexical)
    from yearproj.lexical_retrieval import tokenize
    from yearproj.retrieval_evaluation import _versions

    args.output.mkdir(parents=True, exist_ok=True)
    base, base_bytes = load_variant(args, "E0")
    last = {"baseline": 0, "development": 7, "final": 9}[args.stage]
    freeze_sha256 = file_sha(args.freeze) if args.freeze else None
    evaluator_sha256 = sha(Path(__file__).read_bytes().replace(b"\r\n", b"\n"))
    prior = (
        json.loads(args.selection.read_text(encoding="utf-8"))
        if args.selection
        else None
    )
    if prior and (
        prior["freeze_sha256"] != freeze_sha256
        or prior["benchmark_sha256"] != PILOT_SHA256["holdout"]
        or prior["selection_rule"] != SELECTION_RULE
        or prior["lexical_revision"] != LEXICAL_REVISION
        or prior["evaluator_sha256"] != evaluator_sha256
    ):
        raise ValueError("Условия выбора E9 отличаются от development")
    releases, release_hashes = check_build_releases(args, last, prior)
    datasets, pilot_hashes = datasets_for(args, base)
    language = {
        row["page_id"]: row["language"]
        for row in json_lines(args.root / "data/jsons/v2/page_diagnostics.jsonl")
    }
    variants = {}
    for index in range(last + 1):
        variant = f"E{index}"
        corpus, size = (base, base_bytes) if index == 0 else load_variant(args, variant)
        hashes = corpus.report.sha256
        stats, counts, freq, suffix_terms = corpus_stats(base, corpus, tokenize)
        if index == 0:
            base_freq, base_counts = freq, counts
        changed_terms = sorted(t for t in counts if counts[t] != base_counts[t])
        stats["term_changes"] = [
            {
                "token": t,
                "tf_before": base_counts[t],
                "tf_after": counts[t],
                "df_before": base_freq[t],
                "df_after": freq[t],
            }
            for t in changed_terms
        ]
        models = run_models(corpus, datasets, language, suffix_terms)
        if {m["indexed_pages"] for m in models.values()} != {4971}:
            raise ValueError(f"Неожиданный размер индекса {variant}")
        variants[variant] = {
            "mechanisms": releases[variant]["mechanisms"]
            if variant in releases
            else [],
            "sha256": hashes,
            "release_sha256": release_hashes.get(variant),
            "physical_documents": len(corpus.documents),
            "physical_pages": len(corpus.pages),
            "corpus_bytes": size,
            "corpus_delta_bytes": size - base_bytes,
            "corpus_stats": stats,
            "models": models,
        }
        print(f"Проверен {variant}", flush=True)
    compare_variants(variants)
    if args.stage == "development":
        prior = {
            "selected_for_e9": choose_on_development(variants),
            "selection_rule": SELECTION_RULE,
            "lexical_revision": LEXICAL_REVISION,
            "benchmark_sha256": pilot_hashes["holdout"],
            "freeze_sha256": freeze_sha256,
            "evaluator_sha256": evaluator_sha256,
            "release_hashes": release_hashes,
            "corpus_hashes": {
                "E0": BASE_SHA256,
                **{
                    variant: {
                        "pages": release["corpus_sha256"],
                        "manifest": release["manifest_sha256"],
                    }
                    for variant, release in releases.items()
                },
            },
        }
        write_json(args.output / "selection.json", prior)
    comparison = {
        "lexical_revision": LEXICAL_REVISION,
        "lexical_lock_sha256": sha(
            git(args.lexical, "show", f"{LEXICAL_REVISION}:uv.lock")
        ),
        "versions": _versions(),
        "mode": "global",
        "stage": args.stage,
        "parameters": {
            "top_k": TOP_K,
            "warmup_per_query": 1,
            "latency_repetitions_per_query": REPEATS,
            "blas_and_omp_threads": 1,
            "paired_bootstrap_samples": BOOTSTRAP_SAMPLES,
            "bootstrap_seed": SEED,
            "index_size": "pickle protocol 5 of BM25Okapi or (TfidfVectorizer, CSR), excludes pages",
        },
        "delonghi_protocol": {
            "page_metrics": "Recall and MRR for known supporting-page locators",
            "document_metrics": "full page ranking, distinct document IDs in first-hit order",
            "clarification": "separate unjudged row with diagnostic ranking only",
            "wrong_top_document": "nonempty ranking where first document is outside the documented gold set",
        },
        "benchmark_sha256": pilot_hashes,
        "freeze_sha256": freeze_sha256,
        "evaluator_sha256": evaluator_sha256,
        "selection": prior,
        "variants": variants,
    }
    write_json(args.output / "retrieval_comparison.json", comparison)
    save_reports(args.output, comparison)
    if args.stage == "final":
        compare_matrix = {}
        for variant, control in (("E8", "E0"), ("E9", prior["selected_for_e9"])):
            records = []
            for model, result in variants[variant]["models"].items():
                old = variants[control]["models"][model]
                for dataset, data in result["datasets"].items():
                    summary = data["summary"]
                    reference = old["datasets"][dataset]["summary"]
                    comparison_keys = (
                        "recall_at_5",
                        "recall_at_10",
                        "mrr_at_10",
                        "full_misses",
                        "wrong_top_document",
                        "no_top_document",
                        "nearby_top_document",
                        "document_recall_at_5",
                        "document_recall_at_10",
                        "document_mrr_at_10",
                        "document_full_misses",
                    )
                    records.append(
                        {
                            "model": model,
                            "dataset": dataset,
                            **{
                                key: {
                                    "before": reference[key],
                                    "after": summary[key],
                                    "delta": summary[key] - reference[key]
                                    if summary[key] is not None
                                    else None,
                                }
                                for key in comparison_keys
                            },
                        }
                    )
            compare_matrix[variant] = {"control": control, "comparison": records}
        write_json(
            args.output / "matrix_evaluation.json",
            {
                "lexical_revision": LEXICAL_REVISION,
                "benchmark_sha256": pilot_hashes,
                "variants": compare_matrix,
            },
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--lexical", type=Path, required=True)
    parser.add_argument("--variants", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--stage", choices=("baseline", "development", "final"), required=True
    )
    parser.add_argument("--freeze", type=Path, help="Зафиксированные параметры сборки")
    parser.add_argument("--selection", type=Path, help="selection.json из development")
    args = parser.parse_args()
    for key in ("root", "lexical", "variants", "output", "freeze", "selection"):
        if (path := getattr(args, key)) is not None:
            setattr(args, key, path.resolve())
    if args.stage != "baseline" and not args.freeze:
        parser.error("--freeze обязателен для development и final")
    if (args.stage == "final") != bool(args.selection):
        parser.error("--selection обязателен только для final")
    run(args)


if __name__ == "__main__":
    main()
