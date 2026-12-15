"""Сформировать графики, таблицу рангов и материалы слепого ревью Baseline v3."""

import argparse
import csv
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from evaluate_lexical_v3 import ROOT, read_csv, write_csv

from yearproj.retrieval.retrieval_v3_data import read_jsonl

FINAL_RUNS = {"Final", "R08", "R08.rare", "R14", "R14.split", "R16.e7", "R17.full"}


def _key(text: str) -> tuple[str, ...]:
    """Свернуть пунктуацию и регистр для устранения дословных дублей банка."""
    return tuple(re.findall(r"\w+", text.casefold()))


def independent_candidates(inputs: Path, output: Path, metadata: list[dict]) -> int:
    """Предложить вопросы из неиспользованной части банка по очереди страт."""
    bank = read_csv(inputs / "data/eda/questions_eda_snapshot.csv")
    held = read_csv(inputs / "data/meta/retrieval_v2_holdout.csv")
    pilot = read_csv(ROOT / "data/meta/lexical_v3/query_scenarios.csv")
    blocked = {_key(row["question"]) for row in held}
    blocked.update(_key(row["q0"]) for row in pilot)
    allowed = {row["doc_id"]: row for row in metadata}
    # Сначала рассматриваем устройства за пределами пилота и holdout. Мануал
    # EDA нужен только для стратификации пакета, его ID в поисковый вход не записывается.
    pilot_sources = {row["source_url"] for row in pilot}
    used_documents = {row["manual_id"] for row in bank if row["source"] in pilot_sources}
    used_documents.update(row["doc_id"] for row in held)
    delonghi_gold = inputs / "data/jsons/v2_2/delonghi_pilot/expected_results.jsonl"
    used_documents.update(page["doc_id"] for row in read_jsonl(delonghi_gold)
                          for page in row["supporting_pages"])
    pools = defaultdict(list)
    curator = {}
    for row in bank:
        doc = allowed.get(row["manual_id"])
        normalized = _key(row["question"])
        if (not doc or normalized in blocked or row["source"] in pilot_sources
                or row["manual_id"] in used_documents or row["manual_id"] == "MAN-19"):
            continue
        blocked.add(normalized)
        model = _key(doc["model"])
        explicit_model = bool(model) and " ".join(model) in " ".join(normalized)
        status = "модель в вопросе" if explicit_model else "модель не установлена по формулировке"
        stratum = (doc["device_category"], doc["language_type_candidate"], row["answer_tags"], status)
        candidate = {"bank_id": row["question_id"], "question": row["question"],
                     "source_url": row["source"], "review_status": "pending"}
        pools[stratum].append(candidate)
        curator[row["question_id"]] = {**dict(zip(("category", "manual_language", "evidence_type",
                                                  "model_context"), stratum, strict=True)),
                                      "brand": doc["brand"], "source_manual_eda": row["manual_id"]}
    selected = []
    brands = Counter()
    docs = Counter()
    types = Counter()
    for _ in range(32):
        heads = [(index, pool[0]) for index, pool in pools.items() if pool]
        if not heads:
            break
        stratum, row = min(heads, key=lambda item: (
            types[curator[item[1]["bank_id"]]["evidence_type"]],
            docs[curator[item[1]["bank_id"]]["source_manual_eda"]],
            brands[curator[item[1]["bank_id"]]["brand"]],
            int(item[1]["bank_id"]),
        ))
        pools[stratum].pop(0)
        selected.append(row)
        item = curator[row["bank_id"]]
        brands[item["brand"]] += 1
        docs[item["source_manual_eda"]] += 1
        types[item["evidence_type"]] += 1
    write_csv(output / "independent_queries.csv", selected)
    write_csv(output / "independent_curator.csv", [
        {"bank_id": row["bank_id"], **curator[row["bank_id"]],
         "verified_doc_id": "", "physical_pages": "", "review_decision": ""}
        for row in selected
    ])
    return len(selected)


def review_and_ranks(inputs: Path, output: Path, records: list[dict], run: dict) -> None:
    """Подготовить плоские таблицы, новые пары и проверку смещения по длине."""
    base = inputs / "data/jsons/v2"
    manifest = {item["doc_id"]: item for item in json.loads((base / "corpus_manifest.json").read_bytes())}
    metadata = json.loads((base / "document_metadata.json").read_bytes())
    snapshots = {}
    with (base / "corpus_pages.jsonl").open(encoding="utf-8") as source:
        for line in source:
            page = json.loads(line)
            snapshots[page["doc_id"], page["page_num"]] = page
    old = read_csv(ROOT / "reports/lexical_v2/blind_review.csv")
    old_keys = {(row["q_id"], row["doc_id"], int(row["page_num"])) for row in old}
    context = {row["q_id"]: row for row in read_csv(ROOT / "data/meta/lexical_v3/query_scenarios.csv")}
    new = {("14", "MAN-71", 20), ("14", "MAN-71", 21)}
    leftovers, lengths = [], defaultdict(list)
    columns = ("sample", "q_id", "scenario", "run", "family", "corpus",
               "kind", "rank", "doc_id", "page_num", "page_id", "ranker_score")
    with gzip.open(output / "top10_rankings.csv.gz", "wt", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, columns)
        writer.writeheader()
        for record in records:
            common = {k: record[k] for k in columns[:6]}
            for rank, hit in enumerate(record["manuals"][:10], 1):
                writer.writerow({**common, "kind": "manual", "rank": rank,
                                 "doc_id": hit["doc_id"], "ranker_score": hit["score"]})
            for hit in record["pages"][:10]:
                writer.writerow({**common, "kind": "page", "ranker_score": hit["raw_score"],
                                 **{k: hit[k] for k in ("rank", "doc_id", "page_num", "page_id")}})
            if record["sample"] != "pilot":
                continue
            if record["run"] in FINAL_RUNS and record["scenario"] == "Q3":
                new.update((record["q_id"], p["doc_id"], p["page_num"]) for p in record["pages"][:10])
            if record["run"] == "Final" and record["scenario"] == "Q3":
                m = record["metrics"]
                if not m or m["full_miss"] or record["needs_clarification"]:
                    leftovers.append({**common, "known_gold": json.dumps(record["gold"]),
                                      "gold_manual_rank": m.get("first_gold_doc_rank"),
                                      "first_stage_loss": m.get("stage1_miss"),
                                      "second_stage_loss": m.get("stage2_miss"),
                                      "clarification": record["clarification"],
                                      "first_manual": record["manuals"][0]["doc_id"] if record["manuals"] else "",
                                      "top3_physical_pages": ", ".join(
                                          f"{p['doc_id']}:{p['page_num']}" for p in record["pages"][:3])})
            if record["run"] in {"R05", "R06"} and record["scenario"] == "Q3":
                sizes = run["manual_physical_pages"]
                top = [sizes[hit["doc_id"]] for hit in record["manuals"][:3]]
                pool = [sizes[doc] for doc in record["scope"]]
                lengths[record["family"], record["run"]].append((median(top), median(pool)))
    write_csv(output / "error_examples.csv", leftovers)
    write_csv(output / "manual_length.csv", [
        {"family": family, "run": method, "queries": len(values),
         "median_top3_physical_pages": median(value[0] for value in values),
         "median_scope_physical_pages": median(value[1] for value in values)}
        for (family, method), values in lengths.items()
    ])

    candidates = []
    for index, (qid, doc, page) in enumerate(
        sorted(new - old_keys, key=lambda item: (int(item[0]), int(item[1][4:]), item[2])), 1
    ):
        source = manifest[doc]
        url = (source.get("drive_url") or source["source_url"]).split("#")[0]
        text = " ".join(snapshots[doc, page]["text"].split())
        candidates.append({"candidate_id": f"V3-{index:04d}", "q_id": qid,
                           "question_original": context[qid]["q0"], "doc_id": doc, "page_num": page,
                           "page_id": snapshots[doc, page]["page_id"], "pdf_url": f"{url}#page={page}",
                           "v2_indexable_text_preview": text[:520],
                           "pdf_evidence_status": "pending_visual_review",
                           "review_label": "", "applicability": "", "review_note": ""})
    write_csv(output / "blind_review_additions.csv", candidates)
    independent = independent_candidates(inputs, output, metadata)
    counts = {"old_blind_pairs": len(old_keys), "new_blind_pairs": len(candidates),
              "union_blind_pairs": len(old_keys) + len(candidates),
              "independent_candidates": independent}
    (output / "review_scope.json").write_text(json.dumps(counts, indent=2) + "\n", encoding="utf-8")


def figures(output: Path, rows: list[dict]) -> None:
    """Показать кривые полноты и относительную пользу документных представлений."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    aggregate = {(r["family"], r["run"], r["scenario"]): r for r in rows
                 if r["sample"] == "pilot" and r["slice"] == "all"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    depths = (1, 3, 5, 10, 20, 50, 100)
    for family, axis in zip(("bm25", "tfidf"), axes, strict=True):
        for label, scenario, title in (("R00", "Q0", "Исходный Q0"), ("R01", "Q3", "Плоский Q3"),
                                       ("Final", "Q3", "Двухэтапный Q3"),
                                       ("R17.oracle", "Q3", "Oracle Q3")):
            row = aggregate[family, label, scenario]
            axis.plot(depths, [float(row[f"page_recall_{k}"]) for k in depths], "o-", label=title)
        axis.set(xscale="log", xticks=depths, xticklabels=depths, ylim=(0, 1.05),
                 xlabel="Глубина K", ylabel="Macro Page Recall@K", title=family.upper())
        axis.grid(alpha=0.3)
        axis.legend(loc="lower right", fontsize=8)
    fig.savefig(output / "page_recall.png", dpi=150)
    plt.close(fig)

    runs = ("R03", "R04", "R05", "R06", "R07", "R08", "R08.rare", "R18", "R18.sections", "Final")
    fig, axis = plt.subplots(figsize=(10, 4.5), layout="constrained")
    for family, offset, title in (("bm25", -0.18, "BM25"), ("tfidf", 0.18, "TF-IDF")):
        values = [float(aggregate[family, label, "Q3"]["doc_hit_5"]) for label in runs]
        axis.bar([i + offset for i in range(len(runs))], values, width=0.35, label=title)
    axis.set(xticks=range(len(runs)), xticklabels=runs, ylim=(0, 1.05),
             ylabel="Document Hit Rate@5", title="Ранжирование мануалов на Q3")
    axis.axhline(0.8, ls="--", color="gray", lw=1)
    axis.grid(axis="y", alpha=0.3)
    axis.legend()
    fig.savefig(output / "manual_hit.png", dpi=150)
    plt.close(fig)


def main() -> None:
    """Прочитать результаты и подготовить отдельные материалы для ревью."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run = json.loads((args.output / "run.json").read_bytes())
    rows = read_csv(args.output / "summary.csv")
    with gzip.open(args.output / "query_results.jsonl.gz", "rt", encoding="utf-8") as source:
        records = [json.loads(line) for line in source]
    review_and_ranks(args.inputs, args.output, records, run)
    figures(args.output, rows)


if __name__ == "__main__":
    main()
