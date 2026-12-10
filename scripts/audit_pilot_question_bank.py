"""Read-only diagnostics for the public PR #15 bank and frozen evaluation inputs."""

import argparse
import csv
import json
import re
import subprocess
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from validate_pilot_question_bank import question_key, sha256

ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / "data/meta/benchmark_pilot_v1"
CORPUS = ROOT / "data/jsons/v2"
GOLD = "data/meta/lexical_gold_v2/approved_2026-12-08"
GOLD_REVISION = "c45400bd4bb4db7d11d35aa7844c087bd9ffd9ad"
PRIORITY_MANUALS = {
    "MAN-15",
    "MAN-17",
    "MAN-18",
    "MAN-64",
    "MAN-65",
    "MAN-69",
    "MAN-71",
}
NUMBER = re.compile(
    r"(?<![\w.,])\d+(?:[.,]\d+)?\s*(?:°\s*[cсfф]|мм|см|мин(?:ут\w*)?|"
    r"сек(?:унд\w*)?|мл|л/мин|л|бар|мбар|вт|квт|в|а|гц|%)\b",
    re.IGNORECASE,
)
SAFETY = re.compile(
    r"безопас|давлен|отключ|зазем|напряж|утечк|ожог|авар|опасн|предохран", re.IGNORECASE
)
DIMENSIONS = (
    "split",
    "source",
    "outcome",
    "modality",
    "model_context",
    "complexity",
    "visual_required",
    "evidence_status",
    "original_split",
    "legacy_review_status",
    "reference_source",
    "source_check",
)
REQUIRED = (
    "id",
    "split",
    "coverage_doc_id",
    "question",
    "reference_answer",
    "source",
    "outcome",
    "modality",
    "model_context",
    "complexity",
    "visual_required",
    "evidence_status",
    "evidence_sets",
    "human_review",
)
UNIT_ALIASES = {
    "см": ("cm",),
    "мм": ("mm",),
    "мл": ("ml",),
    "л": ("l", "litres", "liters"),
    "л/мин": ("l/min",),
    "в": ("v", "vdc", "volts"),
    "вт": ("w",),
    "квт": ("kw",),
    "мин": ("min", "minutes"),
    "сек": ("s", "seconds"),
    "гц": ("hz",),
    "бар": ("bar",),
    "мбар": ("mbar",),
    "а": ("a",),
    "°c": ("°с", "℃"),
    "°с": ("°c", "℃"),
}


def read_rows(path):
    """Read UTF-8 JSONL records without interpreting their contents."""
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields=()):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(rows[0]) if rows else fields, lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def git_json(path):
    """Read approved input at its commit without applying another PR."""
    return json.loads(
        subprocess.check_output(["git", "show", f"{GOLD_REVISION}:{path}"], cwd=ROOT)
    )


def key(item):
    return item["doc_id"], item["page_num"]


def all_evidence(row):
    return [item for group in row["evidence_sets"] for item in group]


def labels(rows, field):
    return dict(
        Counter("(null)" if r.get(field) is None else str(r[field]) for r in rows)
    )


def locate_pdfs(manifest, directories):
    """Hash original bytes, retaining missing and mismatched files as distinct outcomes."""
    found = defaultdict(list)
    for root in directories:
        for path in root.rglob("*.pdf"):
            found[path.name].append(path)
    result = []
    for doc in manifest:
        approved = doc["sha256"]
        names = (doc["filename"], doc["doc_id"] + ".pdf")
        paths = sorted({path for name in names for path in found[name]})
        actual = sorted({sha256(path) for path in paths})
        status = ("match" if approved in actual else "mismatch") if paths else "missing"
        result.append(
            {
                "doc_id": doc["doc_id"],
                "filename": doc["filename"],
                "status": status,
                "expected_sha256": approved,
                "observed_sha256": "|".join(actual),
                "copies": len(paths),
            }
        )
    return result


def gold_comparison(rows, legacy):
    """Keep ranked relevance, AND components and OR alternatives separately."""
    answers = git_json(GOLD + "/answers.json")["answers"]
    pilot = {str(x["q_id"]): x for x in git_json(GOLD + "/pilot.json")["questions"]}
    mapped = {r["legacy_id"]: r for r in rows if r["legacy_id"] is not None}
    archived = {r["legacy_id"]: r for r in legacy}
    result = []
    for a in answers:
        q = str(a["q_id"])
        row = mapped.get(q)
        groups = a["components"]
        used = {key(e) for e in all_evidence(row)} if row else set()
        gold = {
            tuple(j["page_key"]) if "page_key" in j else (j["doc_id"], j["page_num"])
            for j in pilot[q]["judgments"]
            if j["grade"] in {2, 3} and j["status"] == "confirmed"
        }
        group_keys = {
            tuple(p) for g in groups for option in g["alternatives"] for p in option
        }
        result.append(
            {
                "gold_id": q,
                "bank_id": row["id"] if row else None,
                "legacy_action": archived[q]["action"],
                "question_identical": row["question"] == a["question"] if row else None,
                "answer_identical": row["reference_answer"] == a["reference_answer"]
                if row
                else None,
                "guidance_identical": row.get("response_guidance")
                == a.get("q3_response_guidance")
                if row
                else None,
                "forbidden_inference_identical": row.get("forbidden_inference")
                == a.get("forbidden_inference")
                if row
                else None,
                "gold_answerability": a["answerability"],
                "open_outcome": row["outcome"] if row else None,
                "q3_device_applicability": a["q3_device_applicability"],
                "needs_model_clarification": a.get("needs_model_clarification"),
                "bank_evidence_status": row["evidence_status"] if row else None,
                "bank_pages": sorted(used),
                "gold_positive_pages": sorted(gold),
                "gold_positive_pages_missing": sorted(gold - used),
                "mandatory_components": groups,
                "component_pages_missing": sorted(group_keys - used),
                "uncovered_resolvable_components": [
                    g["component_id"]
                    for g in groups
                    if g["answerable"] is True
                    and not any(
                        {tuple(p) for p in option} <= used
                        for option in g["alternatives"]
                    )
                ],
            }
        )
    return result


def previous_questions():
    """Gather dated sources of prior exposure. Q0–Q4 are explicit aliases."""
    sources = [
        ("PR10", r["q_id"], r["question"])
        for r in read_csv(ROOT / "data/meta/retrieval_pilot/benchmark.csv")
    ]
    for name, path in (
        ("EDA", "data/eda/questions_eda_snapshot.csv"),
        ("holdout_v2", "data/meta/retrieval_v2_holdout.csv"),
        ("benchmark_qa", "data/meta/benchmark_qa.csv"),
    ):
        for i, row in enumerate(read_csv(ROOT / path), 1):
            if row.get("question"):
                sources.append(
                    (
                        name,
                        row.get("q_id") or row.get("question_id") or str(i),
                        row["question"],
                    )
                )
    path = ROOT / "data/jsons/v2_2/delonghi_pilot/queries.jsonl"
    for i, row in enumerate(read_rows(path), 1):
        sources.append(("DeLonghi_v2.2", str(row.get("q_id", i)), row["query"]))
    path = "data/meta/lexical_v3/query_scenarios.csv"
    raw = subprocess.check_output(
        ["git", "show", f"{GOLD_REVISION}:{path}"], cwd=ROOT
    ).decode("utf-8-sig")
    for row in csv.DictReader(raw.splitlines()):
        sources.extend(
            (f"Gold_v2_{mode}", row["q_id"], row[mode])
            for mode in ("q0", "q1", "q2", "q3", "q4")
        )
    return [item for item in sources if question_key(item[2])]


def ranked_candidates(rows, previous, pages):
    """Nominate pairs for review by character cosine and shared source, with no mutations."""
    normalize = question_key
    vectorizer = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True
    )
    open_questions = [normalize(r["question"]) for r in rows]
    old_questions = [normalize(s[2]) for s in previous]
    x = vectorizer.fit_transform(open_questions + old_questions)
    q_scores = (x[: len(rows)] @ x.T).toarray()
    a = vectorizer.fit_transform([normalize(r["reference_answer"]) for r in rows])
    a_scores = (a @ a.T).toarray()
    exact_prior = []
    prior_candidates = []
    for i, row in enumerate(rows):
        for j, (source, previous_id, question) in enumerate(previous):
            value = float(q_scores[i, len(rows) + j])
            if open_questions[i] == old_questions[j]:
                exact_prior.append(
                    {
                        "id": row["id"],
                        "split": row["split"],
                        "source": source,
                        "prior_id": previous_id,
                    }
                )
            elif value >= 0.62:
                prior_candidates.append(
                    {
                        "id": row["id"],
                        "split": row["split"],
                        "source": source,
                        "prior_id": previous_id,
                        "cosine": round(value, 4),
                        "previous_question": question,
                    }
                )
    cross = []
    docs = [r["coverage_doc_id"] for r in rows]
    linked = [{key(e) for e in all_evidence(r)} for r in rows]
    for i, j in combinations(range(len(rows)), 2):
        a_row, b_row = rows[i], rows[j]
        similarity = float(q_scores[i, j])
        answer = float(a_scores[i, j])
        common = linked[i] & linked[j]
        if (
            similarity >= 0.50
            or (answer >= 0.42 and (common or docs[i] == docs[j]))
            or common
        ):
            cross.append(
                {
                    "a": a_row["id"],
                    "b": b_row["id"],
                    "split_a": a_row["split"],
                    "split_b": b_row["split"],
                    "man_a": docs[i],
                    "man_b": docs[j],
                    "question_cosine": round(similarity, 4),
                    "answer_cosine": round(answer, 4),
                    "same_pages": "|".join(f"{d}:{p}" for d, p in sorted(common)),
                    "question_a": a_row["question"],
                    "question_b": b_row["question"],
                }
            )
    cross.sort(
        key=lambda r: (-max(r["question_cosine"], r["answer_cosine"]), r["a"], r["b"])
    )
    evidence = sorted(set().union(*linked))
    group = defaultdict(list)
    for k in evidence:
        clean = normalize(pages[k]["text"])
        if len(clean) >= 120:
            group[clean].append(k)
    p = vectorizer.fit_transform(list(group))
    by_text = list(group.values())
    page_candidates = [
        {"a": f"{d}:{n}", "b": f"{d2}:{n2}", "cosine": 1.0}
        for keys in by_text
        for (d, n), (d2, n2) in combinations(keys, 2)
        if d != d2
    ]
    similarity = (p @ p.T).tocoo()
    for i, j, val in zip(similarity.row, similarity.col, similarity.data, strict=True):
        if i >= j or val < 0.85:
            continue
        page_candidates.extend(
            {"a": f"{d}:{n}", "b": f"{d2}:{n2}", "cosine": round(float(val), 4)}
            for d, n in by_text[i]
            for d2, n2 in by_text[j]
            if d != d2
        )
    return (
        cross,
        exact_prior,
        prior_candidates,
        sorted(page_candidates, key=lambda r: (-r["cosine"], r["a"], r["b"])),
    )


def semantic_cross_split(rows, model_dir):
    """Rank a bounded review queue with the existing offline multilingual E5 snapshot."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        str(model_dir), device="cpu", local_files_only=True, trust_remote_code=False
    )
    if model.max_seq_length != 512 or model.get_sentence_embedding_dimension() != 384:
        raise ValueError("Expected multilingual-E5-small snapshot")
    vectors = model.encode(
        ["query: " + r["question"].strip() for r in rows],
        batch_size=16,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    development = [i for i, r in enumerate(rows) if r["split"] == "development"]
    validation = [i for i, r in enumerate(rows) if r["split"] == "validation"]
    similarities = vectors[validation] @ vectors[development].T
    pairs = []
    for i, scores in zip(validation, similarities, strict=True):
        for j, score in sorted(
            zip(development, scores, strict=True), key=lambda z: (-z[1], z[0])
        )[:2]:
            pairs.append(
                {
                    "validation": rows[i]["id"],
                    "development": rows[j]["id"],
                    "validation_man": rows[i]["coverage_doc_id"],
                    "development_man": rows[j]["coverage_doc_id"],
                    "cosine": round(float(score), 4),
                    "validation_question": rows[i]["question"],
                    "development_question": rows[j]["question"],
                }
            )
    return sorted(
        pairs, key=lambda r: (-r["cosine"], r["validation"], r["development"])
    )


def compare_manual_versions(pages):
    """Compare every substantive text page of the two suspected De'Longhi versions."""
    keys = [
        sorted(
            k
            for k, v in pages.items()
            if k[0] == doc and len(question_key(v["text"])) >= 120
        )
        for doc in ("MAN-69", "MAN-71")
    ]
    vectors = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True
    ).fit_transform([question_key(pages[k]["text"]) for k in keys[0] + keys[1]])
    comparisons = (vectors[: len(keys[0])] @ vectors[len(keys[0]) :].T).toarray()
    rows = [
        {
            "man69_page": left[1],
            "man71_page": right[1],
            "cosine": round(float(comparisons[i, j]), 4),
        }
        for i, left in enumerate(keys[0])
        for j, right in enumerate(keys[1])
        if comparisons[i, j] >= 0.75
    ]
    return sorted(rows, key=lambda r: (-r["cosine"], r["man69_page"], r["man71_page"]))


def unstated_numbers(answer, text):
    """Identify numeric units missing from cited v2 text, allowing common EN variants."""
    evidence = re.sub(r"\s+", " ", text.casefold()).replace(",", ".")
    missing = []
    for match in NUMBER.finditer(answer):
        value, unit = re.match(r"(\d+(?:[.,]\d+)?)\s*(.+)", match[0]).groups()
        value, unit = value.replace(",", "."), unit.casefold()
        if unit.startswith("мин") and "/" not in unit:
            unit = "мин"
        if unit.startswith("сек"):
            unit = "сек"
        units = "|".join(re.escape(u) for u in (unit, *UNIT_ALIASES.get(unit, ())))
        if not re.search(rf"(?<!\d){re.escape(value)}\s*(?:{units})(?!\w)", evidence):
            missing.append(match[0])
    return list(dict.fromkeys(missing))


def queue_row(row, pages, manuals, reviewed):
    """Emit one expert record and record findings independently of release status."""
    items = all_evidence(row)
    missing = [
        f"{e['doc_id']}:{e['page_num']}"
        for e in items
        if e.get("anchor")
        and question_key(e["anchor"]) not in question_key(pages[key(e)]["text"])
    ]
    blocks = "\n".join(pages[key(e)]["text"] for e in items)
    numbers = unstated_numbers(row["reference_answer"], blocks)
    findings = []
    if not any(e.get("anchor") for e in items):
        findings.append("no_verbatim_anchor")
    if missing:
        findings.append("anchor_not_found_in_v2")
    if not any(e.get("bbox") for e in items):
        findings.append("no_bbox")
    if numbers:
        findings.append("numeric_units_not_found_in_v2")
    if SAFETY.search(row["question"] + " " + row["reference_answer"]):
        findings.append("safety_screen")
    if row["coverage_doc_id"] in PRIORITY_MANUALS:
        findings.append("manual_review")
    if row["evidence_status"] == "historical_relevance":
        findings.append("needs_gold_components")
    if row["outcome"] == "partial":
        findings.append("needs_component_outcomes")
    if row["visual_required"] is None:
        findings.append("unresolved_visual_requirement")
    manual = reviewed.get(row["id"], {})
    priority = manual.get(
        "priority",
        "существенный"
        if any(
            f in findings
            for f in (
                "manual_review",
                "safety_screen",
                "numeric_units_not_found_in_v2",
                "needs_gold_components",
                "anchor_not_found_in_v2",
                "needs_component_outcomes",
            )
        )
        else "незначительный",
    )
    return {
        "id": row["id"],
        "split": row["split"],
        "question": row["question"],
        "answer": row["reference_answer"],
        "outcome": row["outcome"],
        "man": row["coverage_doc_id"],
        "modality": row["modality"],
        "visual_required": row["visual_required"],
        "source": row["source"],
        "source_ref": row.get("source_ref", ""),
        "current_review_status": row["human_review"]["status"],
        "pdf_url": manuals[row["coverage_doc_id"]].get("drive_url", ""),
        "page_sets": json.dumps(
            [[key(e) for e in g] for g in row["evidence_sets"]], ensure_ascii=False
        ),
        "evidence": json.dumps(row["evidence_sets"], ensure_ascii=False),
        "findings": "|".join(findings),
        "numeric_strings_to_review": "|".join(numbers),
        "unmatched_anchor_pages": "|".join(missing),
        "confirmed_issue": manual.get("issue", ""),
        "proposed_fix": manual.get(
            "fix",
            "Сверить все утверждения, модель и достаточность страниц по оригиналу.",
        ),
        "priority": priority,
        "expert_decision": "",
        "expert_comment": "",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pdf-directory", type=Path, action="append", default=[])
    parser.add_argument("--review-notes", type=Path)
    parser.add_argument("--e5-model-dir", type=Path)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    rows = read_rows(BANK / "development_validation.jsonl")
    legacy = read_csv(BANK / "legacy_review.csv")
    coverage = read_csv(BANK / "coverage.csv")
    manifest = json.loads((CORPUS / "corpus_manifest.json").read_bytes())
    pages = {key(row): row for row in read_rows(CORPUS / "corpus_pages.jsonl")}
    profiles = {
        row["doc_id"]: row
        for row in read_rows(ROOT / "data/jsons/v2_2/manual_profiles.jsonl")
    }
    all_items = [e for row in rows for e in all_evidence(row)]
    manuals = {r["doc_id"]: r for r in manifest}
    bad_pages = [
        r["id"]
        for r in rows
        for e in all_evidence(r)
        if type(e["page_num"]) is not int
        or not 1 <= e["page_num"] <= manuals.get(e["doc_id"], {}).get("pages_count", 0)
        or pages.get(key(e), {}).get("page_id") != e["page_id"]
    ]
    notes = json.loads(args.review_notes.read_text()) if args.review_notes else {}
    queue = [queue_row(row, pages, manuals, notes) for row in rows]
    order = {"критический": 0, "существенный": 1, "незначительный": 2}
    queue.sort(key=lambda r: (order[r["priority"]], r["id"]))
    candidates, exact, prior, near_pages = ranked_candidates(
        rows, previous_questions(), pages
    )
    semantic = (
        semantic_cross_split(rows, args.e5_model_dir) if args.e5_model_dir else []
    )
    versions = compare_manual_versions(pages)
    pdfs = locate_pdfs(manifest, args.pdf_directory)
    comparison = gold_comparison(rows, legacy)
    by_split = {
        name: [r for r in rows if r["split"] == name]
        for name in ("development", "validation")
    }

    def manuals_in(items):
        return {r["coverage_doc_id"] for r in items}

    split_pages = [
        {key(e) for r in items for e in all_evidence(r)} for items in by_split.values()
    ]
    split_families = [
        {
            (
                question_key(profiles[doc]["brand"]),
                question_key(profiles[doc]["category"]),
            )
            for doc in manuals_in(items)
        }
        for items in by_split.values()
    ]
    selected_legacy_ids = {
        row["legacy_id"] for row in rows if row["legacy_id"] is not None
    }
    result = {
        "audit_scope": "open_only",
        "gold_revision": GOLD_REVISION,
        "diagnostic_e5_revision": (
            "614241f622f53c4eeff9890bdc4f31cfecc418b3" if args.e5_model_dir else None
        ),
        "sha256": {
            str(p.relative_to(ROOT)): sha256(p)
            for p in [
                *sorted(BANK.glob("*")),
                CORPUS / "corpus_pages.jsonl",
                CORPUS / "corpus_manifest.json",
                ROOT / "data/meta/retrieval_pilot/benchmark.csv",
            ]
        },
        "rows": len(rows),
        "unique_ids": len({r["id"] for r in rows}),
        "unique_normalized_questions": len({question_key(r["question"]) for r in rows}),
        "manuals": len(manifest),
        "physical_pages": len(pages),
        "open_manuals": len(manuals_in(rows)),
        "question_type_field_missing": sum("question_type" not in r for r in rows),
        "coverage_open_count_distribution": dict(
            Counter(int(r["open_draft_count"]) for r in coverage)
        ),
        "columns_missing": {f: sum(f not in r for r in rows) for f in REQUIRED},
        "categories": {f: labels(rows, f) for f in DIMENSIONS},
        "by_split": {
            name: {
                "rows": len(part),
                "manuals": len(manuals_in(part)),
                "categories": {f: labels(part, f) for f in DIMENSIONS},
            }
            for name, part in by_split.items()
        },
        "legacy_actions": dict(Counter(r["action"] for r in legacy)),
        "human_reviews": dict(Counter(r["human_review"]["status"] for r in rows)),
        "evidence": {
            "sets": sum(len(r["evidence_sets"]) for r in rows),
            "items": len(all_items),
            "unique_physical_pages": len({key(e) for e in all_items}),
            "items_without_anchor": sum(not e.get("anchor") for e in all_items),
            "items_without_bbox": sum(not e.get("bbox") for e in all_items),
            "bad_physical_keys": bad_pages,
            "pages_in_both_splits": sorted(set.intersection(*split_pages)),
        },
        "man_in_both_splits": sorted(
            set.intersection(*(manuals_in(part) for part in by_split.values()))
        ),
        "profile_families_in_both_splits": sorted(set.intersection(*split_families)),
        "legacy_evidence_semantics": dict(
            Counter(
                r["page_semantics"]
                for r in read_csv(ROOT / "data/meta/retrieval_pilot/benchmark.csv")
                if r["q_id"] in selected_legacy_ids
            )
        ),
        "queue_findings": dict(
            Counter(f for r in queue for f in r["findings"].split("|") if f)
        ),
        "prior_exact_by_source": dict(Counter(r["source"] for r in exact)),
        "prior_exact_validation_unique_ids": sorted(
            {r["id"] for r in exact if r["split"] == "validation"}
        ),
        "candidate_counts": {
            "public_pairs": len(candidates),
            "cross_split": sum(r["split_a"] != r["split_b"] for r in candidates),
            "near_prior": len(prior),
            "near_pages_across_man": len(near_pages),
            "e5_cross_split_queue": len(semantic),
            "man69_man71_pages": len(versions),
        },
        "pdf_verification": dict(Counter(r["status"] for r in pdfs)),
        "sealed_checked": False,
    }
    for name, data in (("audit.json", result), ("gold_v2_mapping.json", comparison)):
        (out / name).write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    for name, data in (
        ("expert_queue.csv", queue),
        ("duplicate_candidates.csv", candidates),
        ("prior_exact_matches.csv", exact),
        ("prior_near_matches.csv", prior),
        ("pdf_sha256.csv", pdfs),
        ("e5_cross_split_candidates.csv", semantic),
        ("man69_man71_page_candidates.csv", versions),
    ):
        write_csv(out / name, data)
    write_csv(out / "near_evidence_pages.csv", near_pages, ("a", "b", "cosine"))


if __name__ == "__main__":
    main()
