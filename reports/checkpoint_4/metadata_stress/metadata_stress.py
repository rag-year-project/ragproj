"""Diagnostic replay of category conflicts in the released BM25 runtime."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

from yearproj.retrieval.rag_retrieval import RetrievalBackend
from yearproj.retrieval.staged_retrieval import Query, category_key, content_query, model_key


def score(pages, gold):
    p = set(pages)
    return any(s <= p for s in gold)


def pack(result, doc, gold):
    pages = [(hit.doc_id, hit.page_num) for hit in result.pages]
    fs = result.effective_page_scope
    manuals = [(item.doc_id, item.score) for item in result.manuals]
    margin = None
    if len(manuals) >= 2:
        margin = (manuals[0][1] - manuals[1][1]) / max(abs(manuals[0][1]), 1e-12)
    return dict(pages=pages, initial_scope=sorted(result.scope), effective_scope=sorted(fs or ()),
                initial_includes=doc in result.scope, effective_includes=doc in (fs or ()),
                fallback=result.fallback, top_manual=manuals[0][0] if manuals else None,
                margin=margin, status=result.model_status, exact_candidates=result.exact_candidates,
                cer=score(pages, gold))


def retrieve(engine, query, doc, gold):
    q = replace(query, text=content_query(query.text, query.brand, query.category))
    return pack(engine.lexical.search(q, engine.plan, top_k=10), doc, gold)


def signals(base, shadow, gold):
    disagree = bool(shadow["top_manual"] and shadow["top_manual"] not in base["initial_scope"])
    strong = disagree and shadow["margin"] is not None and shadow["margin"] > .12
    front = base["pages"][:8]
    combined = front + [p for p in shadow["pages"] if p not in front][:10-len(front)]
    return dict(disagree=disagree, strong=strong, use_shadow_if_disagree=shadow["cer"] if disagree else base["cer"],
                use_shadow_if_strong=shadow["cer"] if strong else base["cer"],
                blend_if_disagree=score(combined, gold) if disagree else base["cer"])


def summarize(rows, setting):
    subset = [r[setting] for r in rows]
    return dict(
        n=len(rows), initial_includes=sum(s["baseline"]["initial_includes"] for s in subset),
        effective_includes=sum(s["baseline"]["effective_includes"] for s in subset),
        fallback=sum(s["baseline"]["fallback"] for s in subset),
        baseline=sum(s["baseline"]["cer"] for s in subset), broad=sum(r["brand_only"]["cer"] for r in rows),
        **{k:sum(s["signals"][k] for s in subset) for k in (
            "disagree","strong","use_shadow_if_disagree","use_shadow_if_strong","blend_if_disagree",
        )},
        shadow_wins_and_losses=[
            [r["id"], "win" if r["brand_only"]["cer"] else "loss"] for r in rows
            if r["brand_only"]["cer"] != r[setting]["baseline"]["cer"]
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--cp4", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    engine = RetrievalBackend.load("bm25", args.corpus, chunks=args.corpus / "chunks.jsonl")
    profiles = engine.lexical.release.profiles
    brands_by_cat = defaultdict(Counter)
    cats_by_brand = defaultdict(Counter)
    cat_names, brand_names = {}, {}
    for doc in sorted(engine.lexical.eligible):
        profile = profiles[doc]
        b, c = model_key(profile["brand"]), category_key(profile["category"])
        if b and c:
            cats_by_brand[b][c] += 1
            brands_by_cat[c][b] += 1
            cat_names[c], brand_names[b] = profile["category"], profile["brand"]
    rows, skipped = [], Counter()
    with args.review.open(encoding="utf-8-sig", newline="") as stream:
        review = list(csv.DictReader(stream))
    data = [r for r in review if r["stage"] in {"ai_approved", "ai_corrected"}]
    assert len(data) == len({r["id"] for r in data}) == 169
    for row in data:
        doc = row["doc"]
        if doc not in engine.lexical.eligible or doc == "MAN-18":
            skipped["ineligible_or_known_wrong_profile"] += 1
            continue
        p = profiles[doc]
        brand, cat = p["brand"], p["category"]
        alt = sorted(cats_by_brand[model_key(brand)].items(), key=lambda it: (-it[1], it[0]))
        bad = next((cat_names[name] for name, _ in alt if name != category_key(cat)), None)
        if bad is None:
            skipped["no_other_category_for_brand"] += 1
            continue
        known = [{(doc, page) for page in g} for g in json.loads(row["page_sets"])]
        base = Query(text=row["question"], brand=brand, category=cat)
        clean = retrieve(engine, base, doc, known)
        noise = retrieve(engine, replace(base, category=bad), doc, known)
        shadow = retrieve(engine, replace(base, category=""), doc, known)
        assert not noise["initial_includes"], row["id"]
        assert clean["initial_includes"], row["id"]
        rows.append(dict(id=row["id"], split=row["split"], source=doc, associated_category=cat,
                         corrupted_category=bad, brand_only=shadow,
                         clean=dict(baseline=clean, signals=signals(clean, shadow, known)),
                         noisy=dict(baseline=noise, signals=signals(noise, shadow, known))))

    cp4 = []
    for case in json.loads(args.cp4.read_bytes())["questions"]:
        if not case["groups"] or not case["query"]["model"]:
            continue
        q = Query(**case["query"])
        doc = case["doc"]
        c, b = category_key(q.category), model_key(q.brand)
        choices = sorted(brands_by_cat[c].items(), key=lambda it: (-it[1], it[0]))
        bad = next((brand_names[name] for name, _ in choices if name != b), None)
        known = [{(doc, g[0]) for g in case["groups"]}]
        assert all(len(g) == 1 for g in case["groups"])
        clean = retrieve(engine, q, doc, known)
        no_meta = retrieve(engine, replace(q, brand="", category=""), doc, known)
        noisy = retrieve(engine, replace(q, brand=bad), doc, known) if bad else None
        # Diagnostic only: a unique verified catalog match may flag a conflict;
        # it is not permission to answer for another appliance automatically.
        flag = bool(noisy and no_meta["status"] == "confirmed" and len(no_meta["exact_candidates"]) == 1
                    and no_meta["exact_candidates"][0] not in noisy["initial_scope"])
        cp4.append(dict(id=case["id"], source=doc, wrong_brand=bad, baseline=clean,
                        noisy=noisy, no_brand_or_category=no_meta, model_conflict_flag=flag))

    summary = {}
    for split in ("development","validation"):
        group = [r for r in rows if r["split"] == split]
        summary[split] = {setting:summarize(group, setting) for setting in ("clean","noisy")}
    result = dict(summary=summary, skipped=skipped, cp4=cp4, per_query=rows,
                  inputs_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.review,args.cp4)})
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k != "per_query"},ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
