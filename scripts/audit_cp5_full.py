"""Read-only CP5 full-run audit. Only writes derived CSVs in the report directory."""

import csv
import json
from collections import Counter
from math import ceil
from statistics import mean, median

from yearproj.cp5.full import SOURCES, manifest
from yearproj.cp5.fusion import fuse
from yearproj.cp5.inputs import ROOT, digest, fingerprint, index, read
from yearproj.cp5.metrics import score, score_at_cutoffs
from yearproj.cp5.multivector import Index
from yearproj.cp5.protocol import contexts, load
from yearproj.cp5.statistics import _bootstrap, _clusters

R = ROOT / "outputs/cp5-full"
OUT = ROOT / "reports/cp5/full"


def get(path):
    return json.loads((R / path).read_bytes())


def check(ok, label):
    if not ok:
        raise ValueError(label)


def table(name, rows):
    OUT.mkdir(exist_ok=True)
    with (OUT / (name + ".csv")).open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def latency(values):
    return {
        "n_ms": len(values),
        "p50_ms": round(median(values), 1) if values else None,
        "p95_ms": round(sorted(values)[ceil(0.95 * len(values)) - 1], 1)
        if values
        else None,
    }


def audit():
    config = get("config.json")
    journal = get("progress.json")
    done = journal["completed"]
    check(
        len(done) == journal["total"] == 82
        and list(done) == [s["output"] for s in config["steps"]],
        "progress",
    )
    for key, v in done.items():
        check(manifest(R / key) == v["files"], key)
    for k, h in config["inputs"].items():
        check(digest(ROOT / k.replace(chr(92), "/")) == h, k)
    pages = read(R / "baseline/end_to_end-rendered/index.jsonl")
    catalog = {p["page_id"]: fingerprint(p) for p in pages}
    for model in ("colpali", "colqwen"):
        d = R / "indexes" / model
        store = Index(d, get(d / "index.json")["identity"])
        store.verify()
        check(
            len(store.ids) == 5020
            and store.ids == catalog.keys()
            and get(d / "catalog.json") == catalog,
            model,
        )
    print("Verified stages, inputs, indexes", flush=True)
    summary = get("summary.json")
    runs = {}
    retrieval = []
    by_hash = {}
    details = []
    for name, expected in summary["retrieval"].items():
        path = R / ("baseline" if name.startswith("visual-") else "runs") / name
        meta, rows, preds = load(path)
        check(len(rows) == 74, name)
        runs[name] = preds
        scores = [score_at_cutoffs(q, p) for q, p in zip(rows, preds, strict=True)]
        by_hash[meta["predictions"]] = [s["cer@10"] for s in scores]
        check(
            all(
                abs(mean(x[k] for x in scores) - v) < 1e-10 for k, v in expected.items()
            ),
            name,
        )
        check(all(x["grounded_cer@10"] is None for x in scores), name)
        two = [score(q, p, 2)["cer"] for q, p in zip(rows, preds, strict=True)]
        rec = {
            "run": name,
            "n": len(rows),
            "full1": int(sum(x["cer@1"] for x in scores)),
            "full2": int(sum(two)),
            "full5": int(sum(x["cer@5"] for x in scores)),
            "full10": int(sum(x["cer@10"] for x in scores)),
            **{
                k: round(mean(x[k] for x in scores), 5)
                for k in ("recall@10", "mrr@10", "ndcg@10")
            },
            **latency([p["retrieval_ms"] for p in preds if "retrieval_ms" in p]),
        }
        retrieval.append(rec)
        for q, s, t in zip(rows, scores, two, strict=True):
            details.append(
                {
                    "run": name,
                    "id": q["id"],
                    "doc": q["doc_id"],
                    "task": q["task"],
                    "visual": q["visual_required"],
                    "full2": int(t),
                    "full10": int(s["cer@10"]),
                }
            )
    check(len(runs) == 33, "runs")
    profiles = []
    for d in sorted((R / "search").iterdir()):
        name = d.name
        pool, model, mode = name.split("-")
        raw = read(d / "hits.jsonl")
        check(
            [(p["id"], p["hits"]) for p in raw]
            == [(p["id"], p["hits"]) for p in runs[name]],
            name,
        )
        profile = get(d / "profile.json")
        check(profile["pages"] == (4969 if pool == "common" else 5020), name)
        profiles.append({"run": name, **profile})
        if pool == "common":
            for t in ("bm25", "e5"):
                for a, b, c in zip(
                    runs[f"visual-{t}-{mode}"],
                    runs[name],
                    runs[name + "-" + t],
                    strict=True,
                ):
                    check(
                        set(a["scope"]) == set(b["scope"]) == set(c["scope"])
                        and fuse(a["hits"], b["hits"])[:10] == c["hits"],
                        name,
                    )
    check(len(profiles) == 12, "profiles")
    print("Verified rankings and fusion", flush=True)
    generations = []
    cases = []
    common = set()
    for v, source in SOURCES.items():
        base, rows, preds = load(R / source)
        m, _, attached = load(R / "answers" / v)
        by_hash[m["predictions"]] = by_hash[base["predictions"]]
        folder = R / "generation" / v
        cfg = get(folder / "config.json")
        common.add(
            fingerprint(
                {
                    k: cfg[k]
                    for k in (
                        "model",
                        "revision",
                        "parameters",
                        "seed",
                        "prompt_sha256",
                    )
                }
            )
        )
        exported = R / f"contexts/{v}.jsonl"
        check(
            cfg == m["system"]["generation"]
            and digest(exported) == cfg["contexts_sha256"]
            and read(exported) == list(contexts(base, rows, preds, v[0])),
            v,
        )
        traces = read(folder / "trace.jsonl")
        answers = read(folder / "answers.jsonl")
        counts = Counter(t["status"] for t in traces)
        check(counts == summary["statuses"][v] and len(index(traces)) == 74, v)
        for q, p, t, a, b in zip(rows, preds, traces, answers, attached, strict=True):
            check(
                q["id"] == t["id"] == a["id"]
                and all(t[k] == val for k, val in a.items())
                and b == p | a
                and not b.get("assessment"),
                v,
            )
            top = {(h["doc_id"], h["page_num"]) for h in p["hits"][:2]}
            cited = {(h["doc_id"], h["page_num"]) for h in a["citations"]}
            gold = [
                {(h["doc_id"], h["page_num"]) for h in group}
                for group in q["evidence_sets"]
            ]
            check(
                cited <= top and not t.get("validation", {}).get("semantic_verified"), v
            )
            check(
                all((e["doc_id"], e["page_num"]) in top for e in t.get("evidence", [])),
                v,
            )
            errors = sorted(
                {e.split(":")[-1] for e in t.get("validation", {}).get("errors", [])}
            )
            cases.append(
                {
                    "variant": v,
                    "id": q["id"],
                    "status": t["status"],
                    "full2": int(score(q, p, 2)["cer"]),
                    "cited_full": int(any(g <= cited for g in gold)),
                    "cited_any": int(any(g & cited for g in gold)),
                    "pipeline_ms": round(t["pipeline_ms"], 1),
                    "issues": "|".join(errors) or t.get("error", "").split(":")[0],
                }
            )
        generations.append(
            {
                "variant": v,
                **{
                    k: counts[k]
                    for k in (
                        "answered",
                        "partial",
                        "insufficient_evidence",
                        "invalid_response",
                        "truncated",
                        "context_overflow",
                    )
                },
                "answered_full2": sum(
                    c["full2"]
                    for c in cases
                    if c["variant"] == v and c["status"] == "answered"
                ),
                **latency([t["pipeline_ms"] for t in traces]),
            }
        )
    check(len(common) == 1, "generation settings")
    pairs = []
    for f in sorted((R / "comparisons").glob("*.json")):
        data = get(f)
        comp = data["comparison"]
        metric = comp["overall"]["metrics"]["cer@10"]
        left, right = (by_hash[data[side]["predictions"]] for side in ("left", "right"))
        check(
            metric
            == _bootstrap(
                list(zip(_clusters(rows), left, right, strict=True)),
                seed=42,
                n_boot=2000,
                confidence=0.95,
            ),
            f,
        )
        check(
            data["left"]["controls"] == data["right"]["controls"]
            and metric["n_pairs"] == 74
            and metric["n_clusters"] == 40
            and comp["resamples"] == 2000
            and comp["seed"] == 42,
            f,
        )
        pairs.append({"comparison": f.stem, **metric})
    check(len(pairs) == 26, "pairs")
    for name, records in zip(
        ("retrieval", "questions", "profiles", "generation", "cases", "paired"),
        (retrieval, details, profiles, generations, cases, pairs),
        strict=True,
    ):
        table(name, records)
    print("Verified contexts, traces and comparison metadata")


if __name__ == "__main__":
    audit()
