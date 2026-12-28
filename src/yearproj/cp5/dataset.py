"""Structural validation and public dataset audit for CP5."""

import argparse
import json
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from yearproj.config import PROJECT_ROOT

MANIFEST_PATH = PROJECT_ROOT / "data/jsons/v2/corpus_manifest.json"
PILOT_PATH = PROJECT_ROOT / "data/meta/benchmark_pilot_v1/development_validation.jsonl"
GOLD_PATH = PROJECT_ROOT / "data/meta/lexical_gold_v2/approved_2026-12-08/pilot.json"
DEFAULT_DATASET = PROJECT_ROOT / "data/meta/cp5/dataset.jsonl"

TASKS = (
    "text_only",
    "image_only",
    "mixed",
    "multi_page",
    "clarification",
    "insufficient_evidence",
)
SPLITS = ("development", "validation", "test")
MODALITIES = ("text", "image", "mixed")
DIFFICULTIES = ("easy", "medium", "hard")
STATUSES = ("candidate", "approved", "rejected")
EVIDENCE_TYPES = ("text", "diagram", "table", "panel", "illustration", "label", "plot")
UNANSWERABLE = ("clarification", "insufficient_evidence")
JsonRow = Mapping[str, Any]
Page = tuple[str, int]
BBox = tuple[float, float, float, float]
Region = tuple[Page, BBox | None]


@dataclass(frozen=True)
class Document:
    page_count: int
    sha256: str
    brand: str
    category: str
    page_id_stem: str | None = None


def load_manifest(path: Path = MANIFEST_PATH) -> dict[str, Document]:
    records = json.loads(path.read_text(encoding="utf-8-sig"))
    documents: dict[str, Document] = {}
    for row in records:
        key = row["doc_id"]
        if key in documents:
            raise ValueError(f"{path}: repeated document {key}")
        documents[key] = Document(
            row["pages_count"],
            row["sha256"],
            row["brand"],
            row["category"],
            Path(row["filename"]).stem if row.get("filename") else None,
        )
    return documents


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8-sig") as source:
        for number, line in enumerate(source, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: expected a JSON object")  # noqa: TRY004
            rows.append(row)
    if not rows:
        raise ValueError(f"{path}: empty bank")
    return rows


def normalize_question(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold().replace("ё", "е")
    return " ".join(re.findall(r"[^\W_]+", normalized))


def _nonempty(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _normalize_family(value: str) -> str:
    return unicodedata.normalize("NFKC", value).strip().casefold()


def _bbox(value: object) -> BBox:
    if (
        not isinstance(value, list)
        or len(value) != 4
        or any(
            type(coord) not in (int, float) or not 0 <= coord <= 1 for coord in value
        )
    ):
        raise ValueError("bbox must contain four finite numbers in [0, 1]")
    x0, y0, x1, y1 = map(float, value)
    if not (math.isfinite(x0 + y0 + x1 + y1) and x0 < x1 and y0 < y1):
        raise ValueError("bbox must have positive area")
    return x0, y0, x1, y1


def _region(value: object, documents: Mapping[str, Document]) -> Region:
    if not isinstance(value, Mapping):
        raise ValueError("evidence item must be an object")  # noqa: TRY004
    document = value.get("doc_id")
    page = value.get("page_num")
    if not isinstance(document, str) or document not in documents:
        raise ValueError("unknown evidence doc_id")
    if type(page) is not int or not 1 <= page <= documents[document].page_count:
        raise ValueError(f"invalid physical page number for {document}")
    if "pdf_sha256" in value and value["pdf_sha256"] != documents[document].sha256:
        raise ValueError(f"evidence PDF revision mismatch for {document}")
    if "page_id" in value:
        page_id = value["page_id"]
        stem = documents[document].page_id_stem
        suffix = f"_p{page:03d}"
        if (
            not isinstance(page_id, str)
            or not page_id.startswith(f"{document}_")
            or not page_id.endswith(suffix)
            or (stem is not None and page_id != f"{stem}{suffix}")
        ):
            raise ValueError(f"page_id is incompatible with {document} p{page}")
    kind = value.get("type")
    if kind not in EVIDENCE_TYPES or not _nonempty(value.get("locator")):
        raise ValueError("evidence requires a known type and a nonempty locator")
    if "bbox" not in value:
        raise ValueError("evidence requires bbox")
    box = None if kind == "text" and value["bbox"] is None else _bbox(value["bbox"])
    return (document, page), box


def _review(row: JsonRow) -> None:
    review = row.get("human_review")
    if not isinstance(review, Mapping) or not _nonempty(review.get("reviewer")):
        raise ValueError("approval requires human_review.reviewer")
    value = review.get("date")
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError("approval requires human_review.date (YYYY-MM-DD)")
    date.fromisoformat(value)


def _validate_row(
    row: JsonRow,
    documents: Mapping[str, Document],
    require_review: bool,
) -> set[str]:
    for key in ("id", "question", "reference_answer"):
        if not _nonempty(row.get(key)):
            raise ValueError(f"{key} must be a nonempty string")
    for key, allowed in (
        ("task", TASKS),
        ("split", SPLITS),
        ("modality", MODALITIES),
        ("difficulty", DIFFICULTIES),
        ("status", STATUSES),
    ):
        if row.get(key) not in allowed:
            raise ValueError(f"invalid {key}")
    if require_review and row["status"] != "approved":
        raise ValueError("release requires approved records")
    if row["status"] == "approved":
        _review(row)
    task = row["task"]
    modality = row["modality"]
    visual_required = row.get("visual_required")
    if type(visual_required) is not bool:
        raise ValueError("visual_required must be a boolean")
    expected_modality = {"text_only": "text", "image_only": "image", "mixed": "mixed"}
    if task in expected_modality and modality != expected_modality[task]:
        raise ValueError("task and modality disagree")
    if task not in UNANSWERABLE and visual_required != (modality != "text"):
        raise ValueError("visual_required and modality disagree")
    facts = row.get("required_facts")
    if not isinstance(facts, list) or any(not _nonempty(fact) for fact in facts):
        raise ValueError("required_facts must list nonempty strings")
    if not facts and task not in UNANSWERABLE:
        raise ValueError("answerable question requires at least one fact")
    if len(set(facts)) != len(facts):
        raise ValueError("required_facts contains duplicates")
    primary = row.get("doc_id")
    if primary is not None and (
        not isinstance(primary, str) or primary not in documents
    ):
        raise ValueError("unknown question doc_id")
    if primary is None and task not in UNANSWERABLE:
        raise ValueError("answerable question requires a doc_id")
    sets = row.get("evidence_sets")
    if not isinstance(sets, list) or (not sets and task not in UNANSWERABLE):
        raise ValueError("answerable question requires at least one evidence set")
    alternatives: set[frozenset[Region]] = set()
    referenced: set[str] = set()
    for group in sets:
        if not isinstance(group, list) or not group:
            raise ValueError("each alternative evidence set must be a nonempty array")
        regions = frozenset(_region(item, documents) for item in group)
        if len(regions) != len(group) or regions in alternatives:
            raise ValueError("duplicated evidence region or alternative")
        alternatives.add(regions)
        pages = {page for page, _ in regions}
        referenced.update(doc for doc, _ in pages)
        if task == "multi_page" and len(pages) < 2:
            raise ValueError("each multi_page alternative requires at least two pages")
        if visual_required and not any(item["type"] != "text" for item in group):
            raise ValueError("each visual alternative needs a visual region")
        if task == "text_only" and any(item["type"] != "text" for item in group):
            raise ValueError("text_only evidence must have type text")
    if primary is not None and task not in UNANSWERABLE and primary not in referenced:
        raise ValueError("primary doc_id absent from evidence")
    return referenced | ({primary} if primary is not None else set())


def validate(
    rows: Iterable[JsonRow],
    manifest: Mapping[str, Document] | None = None,
    *,
    family_by_doc: Mapping[str, str] | None = None,
    require_review: bool = False,
) -> None:
    """Validate joined splits, including source identity and split disjointness.

    An optional reviewed family map must cover each participating PDF.
    Keep the joined test data within the evaluation owner's environment.
    """
    documents = load_manifest() if manifest is None else manifest
    identifiers: set[str] = set()
    text_keys: dict[str, str] = {}
    source_splits: dict[tuple[str, str], str] = {}
    for number, row in enumerate(rows, 1):
        label = f"row {number}"
        try:
            if not isinstance(row, Mapping):
                raise ValueError("expected an object")  # noqa: TRY004
            doc_ids = _validate_row(row, documents, require_review)
            item_id, split = row["id"], row["split"]
            if item_id in identifiers:
                raise ValueError("duplicated id")
            identifiers.add(item_id)
            question_key = normalize_question(row["question"])
            if not question_key:
                raise ValueError("question contains no words")
            if question_key in text_keys:
                raise ValueError(f"duplicate of {text_keys[question_key]}")
            text_keys[question_key] = item_id
            for doc_id in sorted(doc_ids):
                keys = [("document", doc_id), ("PDF SHA-256", documents[doc_id].sha256)]
                if family_by_doc is not None:
                    family = family_by_doc.get(doc_id)
                    if not _nonempty(family):
                        raise ValueError(
                            f"{doc_id} is missing from the reviewed family map"
                        )
                    keys.append(("device family", _normalize_family(family)))
                for key in keys:
                    if source_splits.setdefault(key, split) != split:
                        raise ValueError(f"{key[0]} {key[1]} occurs in multiple splits")
        except ValueError as exc:
            if isinstance(row, Mapping) and isinstance(row.get("id"), str):
                label += f" ({row['id']})"
            raise ValueError(f"{label}: {exc}") from exc
    if not identifiers:
        raise ValueError("empty dataset")


def _reject_test_rows(rows: Sequence[JsonRow]) -> None:
    if any(row.get("split") == "test" for row in rows):
        raise ValueError("public audit accepts development and validation only")


def _page_keys(row: JsonRow) -> set[Page]:
    return {
        (r["doc_id"], r["page_num"]) for group in row["evidence_sets"] for r in group
    }


def _counts(rows: Sequence[JsonRow], fields: Sequence[str]) -> dict[str, Any]:
    return {
        field: dict(Counter(str(row.get(field)) for row in rows)) for field in fields
    }


def _question_matches(
    left: Sequence[tuple[str, str]],
    right: Sequence[tuple[str, str]],
    *,
    threshold: float,
    same_bank: bool = False,
) -> list[dict[str, Any]]:
    if not left or not right:
        return []
    from sklearn.feature_extraction.text import TfidfVectorizer

    texts = [normalize_question(question) for _, question in [*left, *right]]
    if not any(len(question) >= 2 for question in texts):
        return []
    matrix = TfidfVectorizer(analyzer="char", ngram_range=(2, 5)).fit_transform(texts)
    scores = (matrix[: len(left)] @ matrix[len(left) :].T).tocoo()
    matches = [
        {"left": left[i][0], "right": right[j][0], "cosine": round(float(score), 6)}
        for i, j, score in zip(scores.row, scores.col, scores.data, strict=True)
        if score >= threshold and (not same_bank or i < j)
    ]
    return sorted(
        matches, key=lambda match: (-match["cosine"], match["left"], match["right"])
    )


def _semantic_neighbors(
    cp5: Sequence[tuple[str, str]], prior: Sequence[tuple[str, str]], neighbors: int
) -> dict[str, Any]:
    import numpy as np

    from yearproj.retrieval.dense_encoder import E5, SentenceEncoder

    encoder = SentenceEncoder(E5, offline=True)
    all_questions = [*cp5, *prior]
    query_texts = [E5.prepare(question, query=True) for _, question in all_questions]
    vectors = encoder.model.encode(
        query_texts, batch_size=12, normalize_embeddings=True, show_progress_bar=False
    )
    boundary = len(cp5)
    scores = vectors[:boundary] @ vectors.T
    np.fill_diagonal(scores[:, :boundary], -np.inf)
    comparisons: dict[str, Any] = {"model": E5.model_id, "revision": E5.revision}
    for relation, start, end in (
        ("within_cp5", 0, boundary),
        ("cp5_vs_prior", boundary, len(all_questions)),
    ):
        nearest = np.argsort(-scores[:, start:end], axis=1, kind="stable")[
            :, :neighbors
        ]
        comparisons[relation] = [
            {
                "left": cp5[i][0],
                "right": all_questions[j][0],
                "cosine": round(float(scores[i, j]), 6),
            }
            for i, order in enumerate(nearest)
            for j in order + start
            if np.isfinite(scores[i, j])
        ]
    return comparisons


def public_audit(
    rows: Sequence[JsonRow],
    documents: Mapping[str, Document],
    pilot: Sequence[JsonRow],
    gold: Sequence[JsonRow],
    threshold: float = 0.6,
    semantic_neighbors: int = 0,
    *,
    family_by_doc: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Summarize public sets and flag lexical and evidence overlap for human review."""
    _reject_test_rows(rows)
    _reject_test_rows(pilot)
    _reject_test_rows(gold)
    rows_by_split = {
        split: [row for row in pilot if row["split"] == split]
        for split in sorted({row["split"] for row in pilot})
    }
    new_question_pairs = [(row["id"], row["question"]) for row in rows]
    prior_question_pairs = [(row["id"], row["question"]) for row in pilot] + [
        (f"Gold-{row['q_id']}-{field}", row[field])
        for row in gold
        for field in ("question", "question_original")
    ]
    prior_text_keys: dict[str, list[str]] = {}
    for identifier, question in prior_question_pairs:
        prior_text_keys.setdefault(normalize_question(question), []).append(identifier)
    new_pages = {key for row in rows for key in _page_keys(row)}
    new_docs = {row["doc_id"] for row in rows if row["doc_id"] is not None}
    new_source_docs = new_docs | {doc for doc, _ in new_pages}

    def source_overlap(prior_docs: set[str]) -> dict[str, Any]:
        shared = {
            "overlap_doc_ids": sorted(new_source_docs & prior_docs),
            "overlap_pdf_sha256": sorted(
                {documents[doc].sha256 for doc in new_source_docs}
                & {documents[doc].sha256 for doc in prior_docs}
            ),
        }
        if family_by_doc is not None:
            families = {
                doc: _normalize_family(family)
                for doc, family in family_by_doc.items()
                if _nonempty(family)
            }
            shared["overlap_families"] = sorted(
                {families[doc] for doc in new_source_docs if doc in families}
                & {families[doc] for doc in prior_docs if doc in families}
            )
            shared["prior_docs_without_family"] = sorted(prior_docs - families.keys())
        return shared

    pilot_stats = {}
    for split, split_rows in rows_by_split.items():
        scope_docs = {
            row["coverage_doc_id"] for row in split_rows if row["coverage_doc_id"]
        }
        pages = {key for row in split_rows for key in _page_keys(row)}
        pilot_stats[split] = {
            "n": len(split_rows),
            **_counts(
                split_rows,
                (
                    "modality",
                    "complexity",
                    "visual_required",
                    "outcome",
                    "coverage_doc_id",
                    "evidence_status",
                ),
            ),
            "human_review": dict(
                Counter(row["human_review"]["status"] for row in split_rows)
            ),
            "n_docs": len(scope_docs),
            "brand": dict(
                Counter(
                    documents[row["coverage_doc_id"]].brand
                    for row in split_rows
                    if row["coverage_doc_id"]
                )
            ),
            "category": dict(
                Counter(
                    documents[row["coverage_doc_id"]].category
                    for row in split_rows
                    if row["coverage_doc_id"]
                )
            ),
            **source_overlap(scope_docs | {doc for doc, _ in pages}),
            "overlap_pages": sorted(new_pages & pages),
            "same_page_pairs": [
                {"cp5": row["id"], "pilot": old["id"], "pages": sorted(shared)}
                for row in rows
                for old in split_rows
                if (shared := _page_keys(row) & _page_keys(old))
            ],
        }
    gold_pages_by_id = {
        row["q_id"]: {
            (item["doc_id"], item["page_num"])
            for item in row.get("judgments", ())
            if item.get("status") == "confirmed" and item["grade"] >= 2
        }
        for row in gold
    }
    gold_pages = set().union(*gold_pages_by_id.values())
    gold_docs = {
        row["strict_target_doc"] for row in gold if row.get("strict_target_doc")
    } | {doc for doc, _ in gold_pages}
    exact_prior_pairs = {
        key: prior_text_keys[normalized]
        for key, question in new_question_pairs
        if (normalized := normalize_question(question)) in prior_text_keys
    }
    result = {
        "cp5": {
            "n": len(rows),
            **_counts(
                rows, ("split", "task", "modality", "difficulty", "status", "doc_id")
            ),
            "n_docs": len(new_docs),
            "n_pages": len(new_pages),
            "brand": dict(
                Counter(documents[row["doc_id"]].brand for row in rows if row["doc_id"])
            ),
            "category": dict(
                Counter(
                    documents[row["doc_id"]].category for row in rows if row["doc_id"]
                )
            ),
            "evidence_types": dict(
                Counter(
                    item["type"]
                    for row in rows
                    for group in row["evidence_sets"]
                    for item in group
                )
            ),
        },
        "pilot": pilot_stats,
        "gold": {
            "n": len(gold),
            **_counts(gold, ("answer_type", "strict_target_doc")),
            "brand": dict(
                Counter(
                    documents[row["strict_target_doc"]].brand
                    for row in gold
                    if row.get("strict_target_doc")
                )
            ),
            "category": dict(
                Counter(
                    documents[row["strict_target_doc"]].category
                    for row in gold
                    if row.get("strict_target_doc")
                )
            ),
            **source_overlap(gold_docs),
            "overlap_positive_pages": sorted(new_pages & gold_pages),
            "same_positive_page_pairs": [
                {"cp5": row["id"], "gold": identifier, "pages": sorted(shared)}
                for row in rows
                for identifier, pages in gold_pages_by_id.items()
                if (shared := _page_keys(row) & pages)
            ],
        },
        "exact_prior_matches": list(exact_prior_pairs),
        "exact_prior_pairs": exact_prior_pairs,
        "exact_duplicates_within_prior": [
            identifiers
            for identifiers in prior_text_keys.values()
            if len(identifiers) > 1
        ],
        "lexical_threshold": threshold,
        "within_cp5": _question_matches(
            new_question_pairs, new_question_pairs, threshold=threshold, same_bank=True
        ),
        "cp5_vs_prior": _question_matches(
            new_question_pairs, prior_question_pairs, threshold=threshold
        ),
    }
    if semantic_neighbors:
        result["semantic_neighbors"] = _semantic_neighbors(
            new_question_pairs, prior_question_pairs, semantic_neighbors
        )
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "datasets",
        type=Path,
        nargs="*",
        default=[DEFAULT_DATASET, DEFAULT_DATASET.with_name("grounding.jsonl")],
    )
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument(
        "--families", type=Path, help="Reviewed mapping from doc_id to family ID"
    )
    parser.add_argument("--require-review", action="store_true")
    parser.add_argument(
        "--public-audit", action="store_true", help="Compare public banks"
    )
    parser.add_argument(
        "--threshold", type=float, default=0.6, help="Lexical screening threshold"
    )
    parser.add_argument(
        "--semantic-neighbors",
        type=int,
        default=0,
        help="Public audit only: nearest questions using cached multilingual E5 weights",
    )
    args = parser.parse_args(argv)
    try:
        if not 0 < args.threshold <= 1:
            raise ValueError("threshold must be in (0, 1]")
        if args.semantic_neighbors < 0 or (
            args.semantic_neighbors and not args.public_audit
        ):
            raise ValueError(
                "semantic-neighbors must be nonnegative and requires public audit"
            )
        documents = load_manifest(args.manifest)
        families = (
            json.loads(args.families.read_text(encoding="utf-8-sig"))
            if args.families
            else None
        )
        if families is not None and not isinstance(families, dict):
            raise ValueError("families must be a JSON object")
        rows = [row for path in args.datasets for row in load_jsonl(path)]
        if args.public_audit:
            _reject_test_rows(rows)
        validate(
            rows, documents, family_by_doc=families, require_review=args.require_review
        )
        if args.public_audit:
            result = public_audit(
                rows,
                documents,
                load_jsonl(PILOT_PATH),
                json.loads(GOLD_PATH.read_bytes())["questions"],
                args.threshold,
                args.semantic_neighbors,
                family_by_doc=families,
            )
        else:
            result = {"n": len(rows), "valid": True}
    except (ImportError, OSError, KeyError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
