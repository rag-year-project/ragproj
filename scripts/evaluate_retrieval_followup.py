"""Compare existing staged retrievers and E5 on the grouped retrieval"""

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import subprocess
import sys
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PR8 = "36839938fa804ebc904cd7692ae79511111587a6"
PR9 = "634082401fd4f7ce12e574f9c2f4427325f5e335"
CHECKPOINT = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
CUTOFFS = (1, 3, 5, 10, 20)
INPUTS = ROOT / ".tmp/retrieval-followup-inputs"
BENCHMARK = ROOT / "data/meta/retrieval_pilot/benchmark.csv"
EXTRA_EMBEDDINGS = INPUTS / "query_embeddings.npz"


def blob(revision, path):
    return subprocess.check_output(["git", "show", f"{revision}:{path}"], cwd=ROOT)


def normalize(vectors):
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    assert np.isfinite(norms).all() and (norms > 0).all()
    return vectors / norms


def encode(texts):
    import torch
    from transformers import AutoModel, AutoTokenizer

    cache = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
    path = cache / "models--intfloat--multilingual-e5-small" / "snapshots" / CHECKPOINT
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    encoder = AutoModel.from_pretrained(path, local_files_only=True).eval()
    with torch.inference_mode():
        batch = tokenizer(
            ["query: " + t for t in texts],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        hidden = encoder(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
    return normalize(pooled.numpy()), CHECKPOINT


def evaluate(ranking, gold):
    hits = [i for i, key in enumerate(ranking[:20], 1) if key in gold]
    values = {f"recall_{k}": sum(i <= k for i in hits) / len(gold) for k in CUTOFFS}
    early = [i for i in hits if i <= 10]
    values["hit_10"] = int(bool(early))
    values["mrr_10"] = 1 / early[0] if early else 0
    values["known_precision_10"] = len(early) / 10
    values["known_ap_10"] = sum(j / i for j, i in enumerate(early, 1)) / min(
        len(gold), 10
    )
    return values


def order(lexical, dense, weight, *, constant=10):
    scores = {}
    for ranking, scale in ((lexical, 1 - weight), (dense, weight)):
        for i, key in enumerate(ranking, 1):
            scores[key] = scores.get(key, 0) + scale / (constant + i)
    return sorted(scores, key=lambda key: (-scores[key], int(key[0][4:]), key[1]))


def mean(rows):
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


def prepare():
    meta = json.loads(blob(PR8, "reports/lexical_v3/run.json"))
    releases = [
        (meta["revisions"][v], "data/jsons/" + v) for v in ("v2", "v2_2", "v2_3")
    ]
    for revision, path in [(PR8, "src/yearproj"), *releases]:
        raw = subprocess.check_output(
            ["git", "archive", "--format=zip", revision, path], cwd=ROOT
        )
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            archive.extractall(INPUTS)


def load_vectors():
    corpus = "data/jsons/v2/corpus_pages.jsonl"
    assert (INPUTS / corpus).read_bytes() == blob(PR9, corpus)
    with np.load(
        io.BytesIO(blob(PR9, "data/processed/corpus_page_embeddings_v2.npz")),
        allow_pickle=False,
    ) as archive:
        keys = list(
            zip(archive["doc_ids"].tolist(), archive["page_nums"].tolist(), strict=True)
        )
        vectors = normalize(archive["embeddings"])
    assert len(set(keys)) == len(keys) == 4971 and vectors.shape == (len(keys), 384)
    with np.load(
        io.BytesIO(blob(PR9, "data/processed/question_embeddings.npz")),
        allow_pickle=False,
    ) as archive:
        queries = dict(
            zip(archive["question_ids"].astype(str), archive["embeddings"], strict=True)
        )
    return keys, vectors, queries


def load_cases():
    rows = list(csv.DictReader(io.StringIO(BENCHMARK.read_text(encoding="utf-8-sig"))))
    for column in ("doc_id", "family_group"):
        groups = {
            split: {r[column] for r in rows if r["split"] == split}
            for split in ("train", "validation", "test")
        }
        assert sum(map(len, groups.values())) == len(set.union(*groups.values()))
    source = blob(PR9, "data/eda/questions_eda_snapshot.csv").decode("utf-8-sig")
    original = {
        r["question_id"]: r["question"] for r in csv.DictReader(io.StringIO(source))
    }
    assert all(original[r["q_id"]] == r["question"] for r in rows)
    cases = []
    for row in rows:
        if (
            row["split"] not in {"validation", "test"}
            or row["review_status"] != "pdf_checked"
        ):
            continue
        alternatives = [
            (row["doc_id"], page)
            for page in json.loads(row["alternative_pages"] or "[]")
        ]
        gold = [(row["doc_id"], page) for page in json.loads(row["target_pages"])]
        assert not alternatives or len(gold) == 1
        cases.append(
            (row["split"], row["q_id"], row["question"], "", "", gold, alternatives)
        )
    archive = blob(PR8, "reports/lexical_v3/query_results.jsonl.gz")
    for line in gzip.decompress(archive).splitlines():
        row = json.loads(line)
        if (
            row["family"] == "bm25"
            and row["run"] == "Final"
            and row["sample"] in {"holdout", "delonghi"}
            and row["gold"]
        ):
            q = row["query"]
            cases.append(
                (
                    row["sample"],
                    row["q_id"],
                    q["text"],
                    q["brand"],
                    q["category"],
                    [tuple(key) for key in row["gold"]],
                    [],
                )
            )
    assert [
        sum(c[0] == group for c in cases)
        for group in ("validation", "test", "holdout", "delonghi")
    ] == [16, 33, 8, 7]
    return cases


def encode_extra(cases):
    extra = [c for c in cases if c[0] in {"holdout", "delonghi"}]
    vectors, revision = encode([c[2] for c in extra])
    np.savez_compressed(
        EXTRA_EMBEDDINGS,
        ids=[c[1] for c in extra],
        vectors=vectors,
        checkpoint=revision,
    )


def rankings_for(text, brand, category, dense, bm25, tfidf, release):
    from yearproj.staged_retrieval import Query, SearchPlan, extract_query

    q0 = Query(text)
    auto = extract_query(text, release)
    context = Query(text, brand or auto.brand, category or auto.category)
    model = replace(context, model=auto.model)
    base = SearchPlan(first="maxp", mode="hard", depth=5, expand=True)
    raw5 = bm25.search(q0, base)
    raw3 = bm25.search(q0, replace(base, depth=3))
    rawflat = bm25.search(q0, replace(base, mode="flat"))
    ctx5 = bm25.search(context, base)
    ctxflat = bm25.search(context, replace(base, mode="flat"))
    resolved = bm25.search(model, base)
    routed = (
        resolved
        if resolved.model_status == "confirmed" and len(resolved.exact_candidates) == 1
        else ctx5
    )
    tf5 = tfidf.search(context, replace(base, first="full", expand=False))
    tfsoft = tfidf.search(
        context, replace(base, first="full", mode="soft", expand=False)
    )

    def pages(result):
        return [(p.doc_id, p.page_num) for p in result.pages]

    def restricted(scope):
        return [page for page in dense if page[0] in scope]

    def candidates(result):
        return (
            result.scope
            if result.fallback or not result.shortlisted
            else result.shortlisted
        )

    bm_flat, bm_ctx, bm_ctx_top = pages(rawflat), pages(ctxflat), pages(ctx5)
    dense_ctx, dense_ctx_top = restricted(ctx5.scope), restricted(candidates(ctx5))
    dense_tf_top = restricted(candidates(tf5))
    dense_order = {key: i for i, key in enumerate(dense)}
    return {
        "bm25_flat": bm_flat,
        "bm25_maxp3": pages(raw3),
        "bm25_maxp5": pages(raw5),
        "bm25_context_flat": bm_ctx,
        "bm25_context_maxp5": bm_ctx_top,
        "bm25_context_model": pages(routed),
        "tfidf_context_full5": pages(tf5),
        "tfidf_context_soft": pages(tfsoft),
        "e5_global": dense,
        "e5_context": dense_ctx,
        "bm25_maxp5_e5": restricted(candidates(raw5)),
        "bm25_context_maxp5_e5": dense_ctx_top,
        "tfidf_context_full5_e5": dense_tf_top,
        "rrf_context_full": order(bm_ctx[:100], dense_ctx[:100], 0.5),
        "rrf_context_maxp5": order(bm_ctx_top[:20], dense_ctx_top[:20], 0.25),
        "rrf_global": order(bm_flat[:100], dense[:100], 0.5),
        "e5_rerank_bm25_flat50": sorted(
            (key for key in bm_flat[:50] if key in dense_order), key=dense_order.get
        ),
    }, {
        "context": [context.brand, context.category],
        "scope": sorted(ctx5.scope),
        "explicit_model": auto.model,
        "model_status": resolved.model_status,
        "model_shortlist": sorted(resolved.shortlisted),
    }


def run(cases, output):
    sys.path.insert(0, str(INPUTS / "src"))
    from yearproj.lexical_preprocessing import TextFeatures
    from yearproj.retrieval_v3_data import load_release
    from yearproj.staged_retrieval import StagedRetriever

    release = load_release(INPUTS / "data/jsons")
    keys, vectors, archived = load_vectors()
    release_keys = [
        (p.doc_id, p.page_num) for p in release.original.pages if p.text.strip()
    ]
    assert keys == release_keys
    with np.load(EXTRA_EMBEDDINGS) as cache:
        extra = dict(zip(cache["ids"].tolist(), cache["vectors"], strict=True))
        checkpoint = cache["checkpoint"].item()
    analyzer = TextFeatures(ngrams="chars")
    bm25 = StagedRetriever(release, family="bm25", analyzer=analyzer)
    tfidf = StagedRetriever(release, family="tfidf", analyzer=analyzer)
    trace = {}
    for group, q_id, text, brand, category, pages, alternatives in cases:
        gold = set(pages)
        assert gold and gold.union(alternatives) <= set(keys)
        query = normalize(extra[q_id] if q_id in extra else archived[q_id])
        indices = np.argsort(-(vectors @ query), kind="stable")
        rankings, context = rankings_for(
            text, brand, category, [keys[i] for i in indices], bm25, tfidf, release
        )
        metrics = {}
        for name, ranking in rankings.items():
            assert len(ranking[:20]) == len(set(ranking[:20]))
            acceptable = [gold, *({key} for key in alternatives)]
            values = evaluate(ranking, gold)
            for substitute in acceptable[1:]:
                alternate = evaluate(ranking, substitute)
                values = {
                    key: max(value, alternate[key]) for key, value in values.items()
                }
            values["complete_10"] = int(
                any(group <= set(ranking[:10]) for group in acceptable)
            )
            metrics[name] = values
        trace.setdefault(group, {})[q_id] = {
            "metrics": metrics,
            "gold": sorted(gold),
            "alternatives": alternatives,
            **context,
            "top10": {name: rank[:10] for name, rank in rankings.items()},
        }
    summary = {}
    for group, group_results in trace.items():
        rows = list(group_results.values())
        summary[group] = {
            name: mean([row["metrics"][name] for row in rows])
            for name in rows[0]["metrics"]
        }
    output.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark_sha256": hashlib.sha256(BENCHMARK.read_bytes()).hexdigest(),
        "checkpoint_for_holdout_and_delonghi": checkpoint,
        "pr8": PR8,
        "pr9": PR9,
        "metrics": summary,
        "questions": trace,
    }
    (output / "results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file, lineterminator="\n")
        metrics = list(next(iter(summary["test"].values())))
        writer.writerow(["sample", "n", "configuration", *metrics])
        for group, methods in summary.items():
            for name, values in methods.items():
                writer.writerow(
                    [
                        group,
                        len(trace[group]),
                        name,
                        *(values[label] for label in metrics),
                    ]
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "encode", "evaluate"))
    parser.add_argument("--output", type=Path, default=INPUTS / "results")
    args = parser.parse_args()
    if args.step == "prepare":
        prepare()
    elif args.step == "encode":
        encode_extra(load_cases())
    else:
        run(load_cases(), args.output)
