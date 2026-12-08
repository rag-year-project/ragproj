"""Check the pilot bank against the frozen corpus and its split rules."""

import argparse
import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / "data/meta/benchmark_pilot_v1"
CORPUS = ROOT / "data/jsons/v2"
MODALITIES = {"Text", "Table", "Image", "Mixed", "unknown", "not_applicable"}
OUTCOMES = {"answerable", "partial", "clarify", "insufficient_evidence"}


def jsonl(path):
    with path.open(encoding="utf-8-sig") as file:
        return [json.loads(line) for line in file if line.strip()]


def question_key(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    return " ".join(re.findall(r"[^\W_]+", text))


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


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
        require(row["modality"] in MODALITIES, f"{row_id}: modality")
        require(row["outcome"] in OUTCOMES, f"{row_id}: outcome")
        require(
            row["modality"] != "not_applicable"
            or row["outcome"] == "insufficient_evidence"
            and not row["evidence_sets"],
            f"{row_id}: modality and outcome disagree",
        )
        require(bool(row["reference_answer"].strip()), f"{row_id}: missing answer")
        require(
            row["human_review"]["status"] in {"pending", "approved", "rejected"},
            f"{row_id}: review status",
        )
        if release:
            review = row["human_review"]
            require(
                review["status"] == "approved"
                and review.get("reviewer")
                and review.get("date"),
                f"{row_id}: human approval required",
            )
            require(row["modality"] != "unknown", f"{row_id}: resolve modality")
            require(
                row["model_context"] != "unannotated"
                and row["complexity"] != "unannotated",
                f"{row_id}: resolve model context and complexity",
            )
            require(
                row["evidence_status"]
                in {"sufficient_sets", "support_only", "not_applicable"},
                f"{row_id}: resolve tentative evidence",
            )
            require(
                row["visual_required"] in {True, False}
                or row["modality"] == "not_applicable",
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
        evidence = row["evidence_sets"]
        require(
            evidence or row["outcome"] == "insufficient_evidence",
            f"{row_id}: missing evidence",
        )
        if row["outcome"] == "insufficient_evidence":
            require(bool(row.get("scope_note")), f"{row_id}: missing source scope")
        for group in evidence:
            require(bool(group), f"{row_id}: empty evidence set")
            for item in group:
                key = item["doc_id"], item["page_num"]
                require(
                    key[0] in eligible
                    and pages.get(key) == item["page_id"]
                    and key in pages,
                    f"{row_id}: invalid physical page",
                )
                require(bool(item["locator"].strip()), f"{row_id}: missing locator")
                bbox = item.get("bbox")
                if bbox is not None:
                    require(
                        len(bbox) == 4
                        and 0 <= bbox[0] < bbox[2] <= 1
                        and 0 <= bbox[1] < bbox[3] <= 1,
                        f"{row_id}: normalized bbox",
                    )

    require(
        all(row["split"] in {"development", "validation"} for row in public)
        and all(row["split"] == "independent_test" for row in test),
        "unexpected split placement",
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
