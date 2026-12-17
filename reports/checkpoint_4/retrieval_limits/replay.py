"""Replay archived CP3 rankings; Python standard library only."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


def load_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="Checkout at 1587e8a6f785424e4b2c9a42382048271b2ef52e")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    base = args.snapshot / "reports/benchmark_finalization/ai"
    rankings = defaultdict(dict)
    for row in load_csv(base / "per_question.csv"):
        key, method = row["id"], row["method"]
        assert method not in rankings[key], (key, method)
        rankings[key][method] = row
    manifest = json.loads((args.snapshot / "data/jsons/v2/corpus_manifest.json").read_text(encoding="utf8"))
    pages = {row["doc_id"]: row["pages_count"] for row in manifest}

    def neighbors(keys, radius):
        for key in keys:
            doc, physical = key.split("/")
            for gap in range(1, radius + 1):
                for page in [int(physical) - gap, int(physical) + gap]:
                    if 1 <= page <= pages[doc]:
                        yield f"{doc}/{page}"

    def unique(keys):
        return list(dict.fromkeys(keys))

    per_question = []
    flags = 0
    for label in load_csv(base / "review_template.csv"):
        if label["stage"] not in {"ai_approved", "ai_corrected"}:
            continue
        key, doc = label["id"], label["doc"]
        gold = [{f"{doc}/{p}" for p in group} for group in json.loads(label["page_sets"])]
        assert gold and all(gold)
        rows = rankings[key]
        lists = {m: rows[m]["top10"].split() for m in ("bm25", "e5", "tfidf")}
        assert all(len(v) == len(set(v)) == 10 for v in lists.values())

        def hit(keys):
            return any(group.issubset(keys) for group in gold)

        for method, keys in lists.items():
            assert hit(keys) == (rows[method]["complete_evidence_10"] == "True"), (key, method)
            flags += 1
        bm = lists["bm25"]
        union = set().union(*lists.values())

        def fused(methods):
            scores = defaultdict(float)
            for method in methods:
                for rank, page in enumerate(lists[method], start=1):
                    scores[page] += 1 / (60 + rank)
            lexical_rank = {p: n for n, p in enumerate(bm)}
            return sorted(scores, key=lambda p: (-scores[p], lexical_rank.get(p, 10), p))[:10]

        adj = [p for p in neighbors(bm[:1], 1) if p not in bm]
        ranked = {
            "bm25": bm,
            "rrf_bm25_e5": fused(("bm25", "e5")),
            "rrf_all": fused(("bm25", "e5", "tfidf")),
            "top8_plus_rank1_neighbors": unique(bm[:8] + adj + bm)[:10],
            "three_way_union": sorted(union),
            "uncapped_pm1": unique(bm + list(neighbors(bm, 1))),
            "uncapped_pm2": unique(bm + list(neighbors(bm, 2))),
        }
        flags_here = {name: hit(items) for name, items in ranked.items()}
        original_hit = flags_here["bm25"]
        oracle_new = {}
        for slots in [1, 2]:
            prefix = set(bm[:10 - slots])
            oracle_new[str(slots)] = (
                not original_hit
                and any(group <= union and len(group - prefix) <= slots for group in gold)
            )
        if hit(union):
            assert any(hit(keys) for keys in lists.values()), key
        residue = (
            None if hit(union)
            else "partial" if union.intersection(set().union(*gold))
            else "pdf_seen" if any(p.startswith(doc + "/") for p in union)
            else "no_pdf_page"
        )
        per_question.append({
            "id": key, "split": label["split"], "gold": [sorted(x) for x in gold],
            "flags": flags_here, "oracle_new": oracle_new, "residual": residue,
            "visual_required": label["visual_required"] == "True",
        })

    summary = {}
    for split in ("development", "validation"):
        rows = [r for r in per_question if r["split"] == split]
        summary[split] = {
            "n": len(rows),
            "complete": {k: sum(r["flags"][k] for r in rows) for k in rows[0]["flags"]},
            "new_vs_bm25": {k: [r["id"] for r in rows if r["flags"][k] and not r["flags"]["bm25"]]
                            for k in rows[0]["flags"]},
            "lost_vs_bm25": {k: [r["id"] for r in rows if not r["flags"][k] and r["flags"]["bm25"]]
                             for k in rows[0]["flags"]},
            "oracle_new": {k: [r["id"] for r in rows if r["oracle_new"][k]] for k in ("1", "2")},
            "union_residual": dict(Counter(r["residual"] for r in rows if r["residual"])),
            "visual_required": sum(r["visual_required"] for r in rows),
        }
    assert flags == 507
    result = {"archived_flags_verified": flags, "summary": summary, "per_question": per_question}
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
