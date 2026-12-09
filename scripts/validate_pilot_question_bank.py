"""Check the pilot bank against the frozen corpus and its split rules."""

import argparse
import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Mapping
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / "data/meta/benchmark_pilot_v1"
CORPUS = ROOT / "data/jsons/v2"
LEGACY = ROOT / "data/meta/retrieval_pilot/benchmark.csv"
MODALITIES = {"Text", "Table", "Image", "Mixed", "unknown", "not_applicable"}
OUTCOMES = {"answerable", "partial", "clarify", "insufficient_evidence"}
MODEL_CONTEXTS = {"known", "unknown", "ambiguous", "unannotated"}
COMPLEXITIES = {"simple", "compound", "unannotated"}
REVIEW_STATUSES = {"pending", "approved", "rejected"}
OPEN_SPLITS = {"development", "validation"}
EVIDENCE_OUTCOMES = {
    "historical_relevance": {"answerable", "partial"},
    "draft_sufficient_sets": {"answerable", "partial"},
    "sufficient_sets": {"answerable", "partial"},
    "support_only": {"partial", "clarify", "insufficient_evidence"},
    "not_applicable": {"clarify", "insufficient_evidence"},
}


def jsonl(path):
    with path.open(encoding="utf-8-sig") as file:
        return [json.loads(line) for line in file if line.strip()]


def question_key(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    return " ".join(re.findall(r"[^\W_]+", text))


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def nonempty_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def listed(value: object, choices: Collection[str]) -> bool:
    return isinstance(value, str) and value in choices


def validate_row_shape(rows: list) -> None:
    """Reject malformed base fields before joins and counters use the records."""
    errors = []
    for number, row in enumerate(rows, 1):
        if not isinstance(row, Mapping):
            errors.append(f"row {number}: expected a question object")
            continue
        row_id = row.get("id", f"row {number}")
        for field in ("id", "question", "split", "source", "reference_answer", "outcome", "modality"):
            if not nonempty_text(row.get(field)):
                errors.append(f"{row_id}: missing or invalid {field}")
        for field in ("coverage_doc_id", "legacy_id"):
            if field not in row or row[field] is not None and not nonempty_text(row[field]):
                errors.append(f"{row_id}: missing or invalid {field}")
        if not isinstance(row.get("human_review"), Mapping):
            errors.append(f"{row_id}: human_review must be an object")
    if errors:
        raise ValueError("\n".join(errors))


def check_evidence(
    row: Mapping[str, Any],
    pages: Mapping[tuple[str, int], str],
    eligible: set[str],
    require: Callable[[bool, str], None],
) -> set[tuple[str, int]]:
    """Check a list of alternative sets of distinct canonical physical pages."""
    row_id = row["id"]
    evidence = row.get("evidence_sets")
    status = row.get("evidence_status")
    if not isinstance(evidence, list):
        require(False, f"{row_id}: evidence_sets must be a list")
        return set()
    if listed(status, EVIDENCE_OUTCOMES):
        require(listed(row["outcome"], EVIDENCE_OUTCOMES[status]),
                f"{row_id}: evidence_status and outcome disagree")
        require(bool(evidence) == (status != "not_applicable"),
                f"{row_id}: evidence_status and number of sets disagree")
    else:
        require(False, f"{row_id}: invalid evidence_status")
    result = set()
    for group in evidence:
        if not isinstance(group, list) or not group:
            require(False, f"{row_id}: evidence set must be a nonempty list")
            continue
        seen = set()
        for item in group:
            if not isinstance(item, Mapping):
                require(False, f"{row_id}: evidence item must be an object")
                continue
            doc, number = item.get("doc_id"), item.get("page_num")
            if not isinstance(doc, str) or type(number) is not int or number < 1:
                require(False, f"{row_id}: invalid physical page")
                continue
            key = doc, number
            require(key not in seen, f"{row_id}: duplicate physical page inside evidence set")
            seen.add(key)
            require(
                doc in eligible and key in pages and pages[key] == item.get("page_id"),
                f"{row_id}: invalid physical page",
            )
            require(nonempty_text(item.get("locator")), f"{row_id}: missing locator")
            anchor = item.get("anchor")
            require(anchor is None or nonempty_text(anchor), f"{row_id}: invalid anchor")
            bbox = item.get("bbox")
            if bbox is not None:
                require(
                    isinstance(bbox, list)
                    and len(bbox) == 4
                    and all(type(coord) in {int, float} for coord in bbox)
                    and 0 <= bbox[0] < bbox[2] <= 1
                    and 0 <= bbox[1] < bbox[3] <= 1,
                    f"{row_id}: normalized bbox",
                )
        result.update(seen)
    return result


def validate(bank, sealed=None, *, release=False, pdf_root=None):
    manifest = json.loads((CORPUS / "corpus_manifest.json").read_text(encoding="utf-8"))
    profiles = jsonl(ROOT / "data/jsons/v2_2/manual_profiles.jsonl")
    eligible = {row["doc_id"] for row in profiles if row["eligible_for_index"]}
    pages = {
        (row["doc_id"], row["page_num"]): row["page_id"]
        for row in jsonl(CORPUS / "corpus_pages.jsonl")
    }
    summary = json.loads((bank / "summary.json").read_text(encoding="utf-8"))
    public = jsonl(bank / "development_validation.jsonl")
    test = jsonl(sealed) if sealed else []
    validate_row_shape(public + test)
    with (bank / "coverage.csv").open(newline="", encoding="utf-8-sig") as file:
        queue = list(csv.DictReader(file))
    with (bank / "legacy_review.csv").open(newline="", encoding="utf-8-sig") as file:
        legacy = list(csv.DictReader(file))
    errors = []

    def require(condition, message):
        if not condition:
            errors.append(message)

    require(len(queue) == len(eligible) == 84, "coverage must have 84 rows")
    require({row["doc_id"] for row in queue} == eligible, "coverage document IDs")
    require(
        len({row["legacy_id"] for row in legacy}) == len(legacy) == 181, "legacy IDs"
    )
    require(
        Counter(row["split"] for row in public) == summary["open_by_split"],
        "open split totals",
    )
    require(
        summary["corpus_pages_sha256"] == sha256(CORPUS / "corpus_pages.jsonl"),
        "corpus SHA-256",
    )
    require(summary.get("legacy_sha256") == sha256(LEGACY), "legacy SHA-256")
    require(
        len({row["legacy_id"] for row in public if row["legacy_id"] is not None})
        == sum(row["legacy_id"] is not None for row in public),
        "reused legacy ID",
    )
    if sealed:
        require(len(test) == summary["sealed_draft_size"], "sealed draft size")
        require(
            Counter(row["outcome"] for row in test) == summary["sealed_by_outcome"],
            "sealed outcome totals",
        )
        require(
            Counter(row["modality"] for row in test) == summary["sealed_by_modality"],
            "sealed modality totals",
        )
    if release:
        require(sealed is not None, "release verification needs the sealed bank")

    public_legacy = {
        row["legacy_id"]: row["id"] for row in public if row["legacy_id"] is not None
    }
    exact_exposure = {question_key(row["question"]) for row in legacy}
    for path, column in (
        (ROOT / "data/eda/questions_eda_snapshot.csv", "question"),
        (ROOT / "data/meta/retrieval_v2_holdout.csv", "question"),
    ):
        with path.open(newline="", encoding="utf-8-sig") as file:
            exact_exposure.update(
                question_key(row[column]) for row in csv.DictReader(file)
            )
    exact_exposure.update(
        question_key(row["query"])
        for row in jsonl(ROOT / "data/jsons/v2_2/delonghi_pilot/queries.jsonl")
    )
    require(
        {row["legacy_id"]: row["bank_id"] for row in legacy if row["bank_id"]}
        == public_legacy,
        "legacy queue linkage",
    )
    public_counts = Counter(
        row["coverage_doc_id"] for row in public if row["coverage_doc_id"]
    )
    combined_counts = public_counts.copy()
    ids = set()
    questions = set()
    manuals_by_split = defaultdict(set)
    pages_by_split = defaultdict(set)
    for row in public + test:
        row_id = row["id"]
        question = question_key(row["question"])
        in_test = row["split"] == "independent_test"
        require(row_id not in ids, f"{row_id}: duplicate ID")
        require(
            question and question not in questions,
            f"{row_id}: empty or duplicate question",
        )
        ids.add(row_id)
        questions.add(question)
        require(listed(row.get("modality"), MODALITIES), f"{row_id}: modality")
        require(listed(row.get("outcome"), OUTCOMES), f"{row_id}: outcome")
        require(listed(row.get("model_context"), MODEL_CONTEXTS), f"{row_id}: model_context")
        require(listed(row.get("complexity"), COMPLEXITIES), f"{row_id}: complexity")
        require(
            "visual_required" in row
            and (row["visual_required"] is None or type(row["visual_required"]) is bool),
            f"{row_id}: visual_required must be a boolean or null",
        )
        require(
            row.get("modality") != "not_applicable"
            or row.get("evidence_status") == "not_applicable"
            and not row.get("evidence_sets"),
            f"{row_id}: modality and outcome disagree",
        )
        require(
            listed(row["human_review"].get("status"), REVIEW_STATUSES),
            f"{row_id}: review status",
        )
        if release:
            review = row["human_review"]
            require(
                review.get("status") == "approved"
                and nonempty_text(review.get("reviewer"))
                and nonempty_text(review.get("date")),
                f"{row_id}: human approval required",
            )
            require(row.get("modality") != "unknown", f"{row_id}: resolve modality")
            require(
                row.get("model_context") != "unannotated"
                and row.get("complexity") != "unannotated",
                f"{row_id}: resolve model context and complexity",
            )
            require(
                listed(row.get("evidence_status"), {"sufficient_sets", "support_only", "not_applicable"}),
                f"{row_id}: resolve tentative evidence",
            )
            require(
                type(row.get("visual_required")) is bool or row.get("modality") == "not_applicable",
                f"{row_id}: resolve visual requirement",
            )
        if in_test:
            require(row["legacy_id"] is None, f"{row_id}: reused question in test")
            require(bool(re.fullmatch(r"PB-T\d{3}", row_id)), f"{row_id}: test ID")
            require(
                question not in exact_exposure,
                f"{row_id}: exact match to earlier question",
            )
            if row["coverage_doc_id"]:
                combined_counts[row["coverage_doc_id"]] += 1
        if row["coverage_doc_id"]:
            require(row["coverage_doc_id"] in eligible, f"{row_id}: coverage document")
            manuals_by_split[row["split"]].add(row["coverage_doc_id"])
        if row.get("outcome") == "insufficient_evidence":
            require(nonempty_text(row.get("scope_note")), f"{row_id}: missing source scope")
        pages_by_split[row["split"]].update(check_evidence(row, pages, eligible, require))

    require(
        all(row["split"] in OPEN_SPLITS for row in public)
        and all(row["split"] == "independent_test" for row in test),
        "unexpected split placement",
    )
    require(
        not (manuals_by_split["development"] & manuals_by_split["validation"]),
        "coverage MAN overlap between development and validation",
    )
    require(
        not (pages_by_split["development"] & pages_by_split["validation"]),
        "physical page overlap between development and validation",
    )
    for plan in queue:
        doc_id = plan["doc_id"]
        require(
            public_counts[doc_id] == int(plan["open_draft_count"]),
            f"{doc_id}: open count",
        )
        if sealed:
            require(
                combined_counts[doc_id] == int(plan["target_count"]),
                f"{doc_id}: coverage target",
            )
    if pdf_root:
        for doc in manifest:
            path = pdf_root / doc["filename"]
            require(
                path.is_file() and sha256(path) == doc["sha256"],
                f"{doc['doc_id']}: PDF missing or SHA-256 mismatch",
            )
    if errors:
        raise ValueError("\n".join(errors))
    return {
        "open_questions": len(public),
        "sealed_questions_checked": len(test),
        "coverage_rows": len(queue),
        "legacy_rows": len(legacy),
        "pdf_sha256_checked": len(manifest) if pdf_root else 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, default=BANK)
    parser.add_argument("--sealed", type=Path)
    parser.add_argument("--pdf-root", type=Path)
    parser.add_argument("--release", action="store_true")
    args = parser.parse_args()
    try:
        print(
            json.dumps(
                validate(
                    args.bank, args.sealed, release=args.release, pdf_root=args.pdf_root
                )
            )
        )
    except ValueError as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
