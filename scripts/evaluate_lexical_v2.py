"""Парная диагностика корпуса v2, контекста, фильтров и лексических обработок."""

import argparse
import csv
import hashlib
import json
import platform
import re
import unicodedata
from collections import defaultdict
from dataclasses import asdict
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns

from yearproj.corpus.corpus_loader import load_corpus
from yearproj.evaluation.retrieval_benchmark import load_benchmark
from yearproj.evaluation.retrieval_metrics import aggregate_metrics, evaluate_question
from yearproj.retrieval.lexical_preprocessing import TextFeatures, query_factors
from yearproj.retrieval.lexical_retrieval import BM25Retriever, tokenize
from yearproj.retrieval.retrieval_context import exact_model_pattern, load_devices
from yearproj.retrieval.tfidf_retrieval import TfidfRetriever

_BASE = "dfbb7cbde06b3d43cf35233b0660d0ce8f858c7f"
_V2 = "ef2af5389d2722b6548490b78f82b7b5449c6736"
_METADATA = "56cb851bcecef62b81d68443b8c160710ffbaf33"
_MANIFEST = "892cc1a2048b1366c47ec7bae88f0c1913fecaf065f8026c443ee68f980e0d15"
_V1_SHA = "4b8a81a6bad0a93d8df4f19a2f798bca24b35739f57f8f670183f8bd2c9812d1"
_V2_SHA = "ea327511d47c8c72e64887f2888299367293af39da15a9f6f1a17b1ec69c8b73"
_MODEL_SHA = "8469e5a0ed442e3db690d26b064856102f56225efef187b3ce5ce0751fda0b58"
_META_SHA = "6eeba4db737984a7a1eb9aa802d5856e0e896f0decb36c8ddc60a8139f2ac6d9"
_PATTERN = re.compile(r"((?:[a-zа-яё]+\s+){2,5})\(([A-ZА-ЯЁ]{2,5})\)")


def digest(path):
    """Хеш прочитанного файла."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def abbreviations(pages):
    """Извлечь одноимённые расшифровки из всего корпуса до поиска."""
    found = defaultdict(dict)
    for page in pages:
        for match in _PATTERN.finditer(" ".join(page.text.split())):
            short = match[2].lower()
            words = tuple(match[1].split()[-len(short):])
            if "".join(word[0] for word in words) == short:
                found[short].setdefault(words, (page.doc_id, page.page_num))
    return {short: next(iter(sources.items())) for short, sources in found.items() if len(sources) == 1}


def run_queries(retriever, questions, contexts, catalog, *, query_field, treatment,
                tokenizer, dictionary, outline):
    """Выполнить один сценарий и оценить найденные физические страницы."""
    records = []
    measures = []
    for q in questions:
        ctx = contexts.get(q.q_id, {})
        query = ctx.get(query_field, q.question)
        brand, category = ctx.get("brand", ""), ctx.get("category", "")
        allowed = None
        weights = None
        wanted = tokenizer(query)
        if treatment == "brand_filter":
            allowed = catalog.filter(brand=brand)
        elif treatment == "class_filter":
            allowed = catalog.filter(brand=brand, category=category)
        elif treatment == "oracle":
            allowed = frozenset({q.doc_id})  # Разрешён только диагностический сценарий.
        elif treatment == "device":
            # URL сам по себе не разрешает жёстко исключать документы модели.
            if ctx.get("model_status") == "source_verified":
                allowed = catalog.identify(ctx["model"], brand=brand) or None
        elif treatment == "weighted":
            weights = query_factors(wanted)
        elif treatment == "synonyms":
            tokens = set(wanted)
            weights = {}
            for acronym, (expanded, _) in dictionary.items():
                if acronym in tokens:
                    weights.update({term: 0.5 for term in expanded if term not in tokens})
                elif " ".join(expanded) in " ".join(wanted) and acronym not in tokens:
                    weights[acronym] = 0.5
        started = perf_counter_ns()
        hits = retriever.search(query, top_k=4971 if treatment in {"soft_metadata", "outline"} else 100,
                                allowed_docs=allowed, term_weights=weights or None)
        if treatment == "soft_metadata" and (preferred := catalog.filter(brand=brand, category=category)):
            scale = max((abs(hit.score) for hit in hits), default=0)
            hits = sorted(hits, key=lambda h: -(h.score + .15 * scale * (h.doc_id in preferred and h.score > 0)))
        if treatment == "outline":
            ordered = f" {' '.join(wanted)} "
            scale = max((abs(hit.score) for hit in hits), default=0)
            hits = sorted(hits, key=lambda h: -(h.score + .15 * scale * any(
                f" {title} " in ordered for title in outline.get((h.doc_id, h.page_num), ()))))
        elapsed = perf_counter_ns() - started
        keys = [(hit.doc_id, hit.page_num) for hit in hits[:100]]
        gold = q.relevant_pages
        metric = evaluate_question(keys, gold)
        measures.append(metric)
        entry = {"q_id": q.q_id, "query": query, "status": q.annotation_status,
                 "allowed_documents": sorted(allowed) if allowed is not None else None,
                 "query_ns": elapsed, "metrics": asdict(metric) if metric else None,
                 "hits": [{"doc_id": hit.doc_id, "page_num": hit.page_num, "rank": rank,
                           "score": hit.score} for rank, hit in enumerate(hits[:10], 1)]}
        if gold:
            gold_set = set(gold)
            target_category = catalog.devices[q.doc_id].category
            compatible = [catalog.devices[doc].category == target_category for doc, _ in keys[:10]]
            entry.update(
                gold=[list(pair) for pair in gold],
                recall_deep={str(k): len(gold_set.intersection(keys[:k])) / len(gold_set) for k in (20, 50, 100)},
                gold_ranks={f"{doc}:{page}": keys.index((doc, page)) + 1 if (doc, page) in keys else None
                            for doc, page in gold},
                page_hit_at_10=bool(gold_set.intersection(keys[:10])),
                doc_hit_at_10=any(doc == q.doc_id for doc, _ in keys[:10]),
                category_hit_at_10=any(compatible),
                incompatible_at_10=len(compatible) - sum(compatible), returned=len(compatible),
                filter_keeps_target=allowed is None or q.doc_id in allowed,
            )
        records.append(entry)
    judged = [row for row in records if row["metrics"] is not None]
    total = sum(row["returned"] for row in judged)
    return {"quality": {**asdict(aggregate_metrics(measures)),
                        **{name: mean(row[name] for row in judged) for name in
                           ("page_hit_at_10", "doc_hit_at_10", "category_hit_at_10", "filter_keeps_target")},
                        "full_misses_at_10": sum(not row["page_hit_at_10"] for row in judged),
                        "incompatible_share_at_10": sum(row["incompatible_at_10"] for row in judged) / total if total else None,
                        "recall_deep": {str(k): mean(row["recall_deep"][str(k)] for row in judged) for k in (20, 50, 100)}},
            "median_query_ns": median(row["query_ns"] for row in records), "queries": records}


def main():
    """Читать закреплённые входы, построить индексы и сохранить итоговый JSON."""
    from nltk.stem.snowball import RussianStemmer
    from pymorphy3 import MorphAnalyzer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    v2 = args.inputs / "v2"
    metadata = args.inputs / "v2_1" / "retrieval_metadata.json"
    mk = metadata.with_name("model_keys.json")
    c1 = load_corpus(args.v1 / "corpus_manifest.json", args.v1 / "corpus_pages.jsonl")
    c2 = load_corpus(v2 / "corpus_manifest.json", v2 / "corpus_pages.jsonl")
    if (c1.report.sha256 != {"manifest": _MANIFEST, "pages": _V1_SHA}
            or c2.report.sha256 != {"manifest": _MANIFEST, "pages": _V2_SHA}
            or digest(metadata) != _META_SHA or digest(mk) != _MODEL_SHA):
        raise ValueError("Не тот снимок корпуса или метаданных")
    old = {(p.doc_id, p.page_num): p for p in c1.pages}
    new = {(p.doc_id, p.page_num): p for p in c2.pages}
    if old.keys() != new.keys() or any(old[key].page_id != new[key].page_id for key in old):
        raise ValueError("Физические ключи изменились")
    catalog = load_devices(metadata, mk, c2.documents)
    ctx_path = Path("data/meta/lexical_v2/query_context.csv")
    with ctx_path.open(encoding="utf-8", newline="") as stream:
        contexts = {row["q_id"]: row for row in csv.DictReader(stream)}
    pilot = load_benchmark(Path("data/meta/lexical_pilot/extended.csv"), c2.documents)
    holdout = load_benchmark(args.inputs / "retrieval_v2_holdout.csv", c2.documents)
    if set(contexts) != {q.q_id for q in pilot.questions} or any(
        (contexts[q.q_id]["question_original"], contexts[q.q_id]["annotation_status"]) != (q.question, q.annotation_status)
        for q in pilot.questions
    ):
        raise ValueError("Контекст не соответствует замороженному пилоту")
    docs = json.loads((v2 / "document_metadata.json").read_bytes())
    outline = defaultdict(set)
    for doc in docs:
        for _, title, num in doc["outline"]:
            tokens = tokenize(title)
            if (doc["doc_id"], num) in new and len(tokens) >= 2 and len(title) >= 8:
                outline[doc["doc_id"], num].add(" ".join(tokens))
    dictionary = abbreviations(c2.pages)
    morph = MorphAnalyzer()
    lemma = lru_cache(maxsize=100_000)(lambda term: morph.parse(term)[0].normal_form)
    stem = lru_cache(maxsize=100_000)(RussianStemmer().stem)
    variants = {
        "baseline": tokenize, "unicode": TextFeatures(), "yo": TextFeatures(fold_yo=True),
        "technical": TextFeatures(technical=True), "stops": TextFeatures(drop_stops=True),
        "lemma": TextFeatures(morphology=lemma), "stem": TextFeatures(morphology=stem),
        "bigrams": TextFeatures(ngrams="bigrams"), "chars": TextFeatures(ngrams="chars"),
        "enhanced": TextFeatures(fold_yo=True, technical=True, drop_stops=True, morphology=lemma, ngrams="bigrams"),
        "parameters": tokenize,
    }
    executions = {"original_v1": ("v1", "baseline", "question_original", "global")}
    executions.update({"original_v2": ("v2", "baseline", "question_original", "global"),
                       "brand": ("v2", "baseline", "question_with_brand", "global"),
                       "brand_category": ("v2", "baseline", "question_with_brand_category", "global"),
                       "brand_filter": ("v2", "baseline", "question_with_brand", "brand_filter"),
                       "category_filter": ("v2", "baseline", "question_with_brand", "class_filter"),
                       "soft_metadata": ("v2", "baseline", "question_with_brand", "soft_metadata"),
                       "device_diagnostic": ("v2", "baseline", "question_with_device", "device"),
                       "oracle_only": ("v2", "baseline", "question_original", "oracle"),
                       "synonyms": ("v2", "baseline", "question_with_brand", "synonyms"),
                       "weights": ("v2", "baseline", "question_with_brand", "weighted"),
                       "outline": ("v2", "baseline", "question_with_brand", "outline")})
    executions.update({key: ("v2", key, "question_with_brand", "global")
                       for key in variants if key not in {"baseline", "enhanced"}})
    executions["enhanced_unweighted"] = ("v2", "enhanced", "question_with_brand", "global")
    executions["enhanced"] = ("v2", "enhanced", "question_with_brand", "weighted")
    results = {"revision": args.revision, "versions": {n: version(n) for n in
               ("scipy", "numpy", "scikit-learn", "rank-bm25", "pymorphy3", "pymorphy3-dicts-ru", "nltk")},
               "python": platform.python_version(), "environment": platform.platform(),
               "inputs": {"v1": _BASE, "v2": _V2, "v2.1": _METADATA, "manifest_sha256": _MANIFEST,
                          "v1_sha256": _V1_SHA, "v2_sha256": _V2_SHA, "metadata_sha256": _META_SHA,
                          "model_keys_sha256": _MODEL_SHA, "pilot_sha256": pilot.sha256,
                          "holdout_sha256": holdout.sha256, "query_context_sha256": digest(ctx_path),
                          "outlines_sha256": digest(v2 / "document_metadata.json")},
               "corpus": {"documents": len(c2.documents), "pages": len(new),
                          "changed_texts": sum(old[k].text != new[k].text for k in new),
                          "outline_pages": len(outline), "outline_documents": len({doc for doc, _ in outline})},
               "dictionary": dictionary, "runs": {}, "holdout": {}}
    literal_models = {key: exact_model_pattern(key) for key in catalog.keys
                      if any(char.isdigit() for char in key)}
    results["identification"] = {
        "pilot": [
            {"q_id": q.q_id, "model_status": contexts[q.q_id]["model_status"],
             "source_model": contexts[q.q_id]["model"],
             "candidates": sorted(catalog.identify(contexts[q.q_id]["model"], brand=contexts[q.q_id]["brand"])),
             "evaluation_target": q.doc_id if q.relevant_pages else None}
            for q in pilot.questions
        ],
        "extra": [
            {"q_id": q.q_id,
             "candidates": sorted({doc for key, pattern in literal_models.items()
                                   if pattern.search(unicodedata.normalize("NFKC", q.question).casefold())
                                   for doc in catalog.keys[key]}),
             "evaluation_target": q.doc_id} for q in holdout.questions
        ],
    }
    texts = defaultdict(list)
    for page in c2.pages:
        texts[page.doc_id].append(unicodedata.normalize("NFKC", page.text).casefold())
    coverage = defaultdict(list)
    for key, pattern in literal_models.items():
        for doc_id in catalog.keys[key]:
            if any(pattern.search(text) for text in texts[doc_id]):
                coverage[doc_id].append(key)
    results["identification"]["exact_model_keys_in_own_text"] = dict(sorted(coverage.items()))
    configs = dict.fromkeys((snap, config) for snap, config, _, _ in executions.values())
    for snap, config in configs:
        pages = (c1 if snap == "v1" else c2).pages
        analyzer = variants[config]
        for name in ("bm25", "tfidf"):
            started = perf_counter_ns()
            if name == "bm25":
                ret = BM25Retriever(pages, tokenizer=analyzer, **({"k1": 1.2, "b": .5} if config == "parameters" else {}))
            else:
                ret = TfidfRetriever(pages, tokenizer=analyzer, sublinear_tf=config == "parameters")
            elapsed = perf_counter_ns() - started
            build = {"index_build_ns": elapsed, "indexed_pages": len(pages) - ret.excluded_page_count}
            if config == "baseline" and build["indexed_pages"] != 4971:
                raise ValueError("Несовместимое число страниц исходного индекса")
            for case, (version_, variant, field, treatment) in executions.items():
                if (version_, variant) != (snap, config):
                    continue
                scored = run_queries(ret, pilot.questions, contexts, catalog, query_field=field,
                                     treatment=treatment, tokenizer=analyzer, dictionary=dictionary, outline=outline)
                results["runs"].setdefault(case, {"configuration": [version_, variant, field, treatment]})[name] = build | scored
            if snap == "v2" and config in {"baseline", "enhanced", "lemma", "stem", "bigrams", "chars"}:
                other = run_queries(ret, holdout.questions, {}, catalog, query_field="question_original",
                                    treatment="weighted" if config == "enhanced" else "global",
                                    tokenizer=analyzer, dictionary=dictionary, outline=outline)
                results["holdout"].setdefault(config, {})[name] = build | other
        print(snap, config, flush=True)
    for snap, reference in (("v1", Path("reports/lexical_pilot/run-01.json")), ("v2", v2 / "lexical_v2.json")):
        peer = json.loads(reference.read_bytes())
        for name in ("bm25", "tfidf"):
            done = results["runs"][f"original_{snap}"][name]
            for a, b in zip(peer["models"][name]["queries"], done["queries"], strict=True):
                clean = [{k: value for k, value in hit.items() if k != "page_id"} for hit in a["hits"]]
                if a["q_id"] != b["q_id"] or a["metrics"] != b["metrics"] or clean != b["hits"]:
                    raise ValueError(f"Не воспроизведён отчёт {snap} {name} {a['q_id']}")
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(results, stream, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
