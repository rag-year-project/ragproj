"""Per-question CP5 scores for ordered page retrieval and reviewed answers."""

from collections.abc import Sequence
from math import fsum, isfinite, log2
from statistics import mean
from typing import Any, cast

from yearproj.evaluation.answer_evaluation import (
    AnswerReview,
    ClaimReview,
    Rating,
    score_answer,
)
from yearproj.evaluation.retrieval_metrics import PageKey

type Record = dict[str, Any]
type Scores = dict[str, float | None]
type Box = tuple[float, float, float, float]
type Evidence = tuple[PageKey, Box | None, bool]

RANK_METRICS = ("recall", "precision", "mrr", "ndcg", "document_recall", "cer")
GROUNDING_METRICS = (
    "region_hit",
    "mean_iou",
    "visual_evidence_recall",
    "grounding_page_precision",
    "grounded_cer",
)
ANSWER_METRICS = (
    "answer_correctness",
    "answer_completeness",
    "faithfulness",
    "citation_correctness",
    "citation_coverage",
    "unsupported_claim_rate",
    "clarification_quality",
    "abstention_quality",
)
MEASUREMENTS = ("retrieval_ms", "generation_ms", "total_ms", "peak_rss_bytes")
CUTOFFS = (1, 5, 10)
JUDGE_FIELDS = ("model", "revision", "prompt_sha256", "config_sha256")


def _doc_id(doc: object) -> str:
    if not isinstance(doc, str) or not doc or doc.strip() != doc:
        raise ValueError(f"Invalid document ID: {doc!r}")
    return doc


def _page(record: Record) -> PageKey:
    page_num = record.get("page_num")
    if type(page_num) is not int or page_num < 1:
        raise ValueError(f"Invalid physical page number: {page_num!r}")
    return _doc_id(record.get("doc_id")), page_num


def _list_of_records(records: object, field: str) -> list[Record]:
    if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
        raise ValueError(f"{field} must be a list of objects")
    return records


def _box(value: object) -> Box:
    if (
        not isinstance(value, (tuple, list))
        or len(value) != 4
        or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in value)
    ):
        raise ValueError(f"Invalid normalized bbox: {value!r}")
    x0, y0, x1, y1 = map(float, value)
    if x0 >= x1 or y0 >= y1:
        raise ValueError(f"Degenerate or inverted bbox: {value!r}")
    return x0, y0, x1, y1


def box_iou(left: Sequence[float], right: Sequence[float]) -> float:
    """Intersection over union for two normalized top-left-origin rectangles."""
    return _iou(_box(left), _box(right))


def _iou(left: Box, right: Box) -> float:
    a, b, c, d = left
    x, y, z, w = right
    # Factor out common scales before multiplying lengths.
    # This keeps tiny but representable side lengths from losing area to underflow.
    width = max(c - a, z - x)
    height = max(d - b, w - y)
    intersection = (
        max(0.0, min(c, z) - max(a, x))
        / width
        * (max(0.0, min(d, w) - max(b, y)) / height)
    )
    union = (c - a) / width * ((d - b) / height) + (z - x) / width * ((w - y) / height)
    union -= intersection
    if intersection == 0:
        return 0.0
    return min(1.0, intersection / union)


def _evidence(row: Record) -> list[set[Evidence]]:
    alternatives = row.get("evidence_sets", [])
    if not isinstance(alternatives, list):
        raise TypeError("evidence_sets must be a list of alternatives")
    result: list[set[Evidence]] = []
    for combination in alternatives:
        entries = _list_of_records(combination, "evidence combination")
        if not entries:
            raise ValueError("Evidence alternatives must contain at least one entry")
        result.append(
            {
                (
                    _page(entry),
                    _box(entry["bbox"]) if entry.get("bbox") is not None else None,
                    entry.get("type") != "text",
                )
                for entry in entries
            }
        )
    return result


def _retrieved_pages(pred: Record) -> tuple[dict[PageKey, tuple[Box, ...]], bool]:
    page_hits: dict[PageKey, tuple[Box, ...]] = {}
    grounding = pred.get("grounding_evaluated", False)
    if type(grounding) is not bool:
        raise ValueError("grounding_evaluated must be a boolean")
    for hit in _list_of_records(pred.get("hits"), "hits"):
        page = _page(hit)
        regions = hit.get("regions", [])
        if not isinstance(regions, list):
            raise TypeError("regions must be a list of normalized bboxes")
        boxes = tuple(dict.fromkeys(_box(region) for region in regions))
        grounding = grounding or "regions" in hit
        page_hits.setdefault(page, boxes)
    return page_hits, grounding


def _document_top(
    pred: Record, page_hits: dict[PageKey, tuple[Box, ...]], k: int
) -> set[str]:
    if "document_hits" in pred:
        docs = pred["document_hits"]
        if not isinstance(docs, list):
            raise ValueError("document_hits must be an ordered list of document IDs")
        distinct = dict.fromkeys(map(_doc_id, docs))
    else:
        distinct = dict.fromkeys(doc for doc, _ in page_hits)
    return set(list(distinct)[:k])


def _ranking(
    alternatives: list[set[PageKey]],
    top: dict[PageKey, tuple[Box, ...]],
    docs: set[str],
    k: int,
) -> Scores:
    if not alternatives:
        return dict.fromkeys(RANK_METRICS)
    relevant = set.union(*alternatives)
    ranks = [rank for rank, page in enumerate(top, start=1) if page in relevant]
    dcg = fsum(1 / log2(rank + 1) for rank in ranks)
    ideal = fsum(1 / log2(rank + 1) for rank in range(1, min(len(relevant), k) + 1))
    doc_alternatives = [{doc for doc, _ in pages} for pages in alternatives]
    return {
        "recall": max(
            len(pages.intersection(top)) / len(pages) for pages in alternatives
        ),
        "precision": len(ranks) / k,
        "mrr": 1 / ranks[0] if ranks else 0.0,
        "ndcg": dcg / ideal,
        "document_recall": max(
            len(option & docs) / len(option) for option in doc_alternatives
        ),
        "cer": float(any(pages.issubset(top) for pages in alternatives)),
    }


def _matched_count(matrix: list[list[float]], threshold: float) -> int:
    """Maximum cardinality matching using augmenting paths."""
    owners: dict[int, int] = {}

    def assign(row: int, seen: set[int]) -> bool:
        for column, overlap in enumerate(matrix[row]):
            if overlap < threshold or column in seen:
                continue
            seen.add(column)
            if column not in owners or assign(owners[column], seen):
                owners[column] = row
                return True
        return False

    return sum(assign(row, set()) for row in range(len(matrix)))


def _grounding(
    alternatives: list[set[Evidence]],
    top: dict[PageKey, tuple[Box, ...]],
    evaluated: bool,
    threshold: float,
) -> Scores:
    visual_alternatives = [
        (
            option,
            sorted(
                (page, box)
                for page, box, visual in option
                if box is not None and visual
            ),
        )
        for option in alternatives
        if all(box is not None for _, box, visual in option if visual)
    ]
    visual_alternatives = [
        (option, boxes) for option, boxes in visual_alternatives if boxes
    ]
    if not evaluated or not visual_alternatives:
        return dict.fromkeys(GROUNDING_METRICS)

    predicted = [(page, box) for page, boxes in top.items() for box in boxes]
    predicted_pages = {page for page, _ in predicted}
    gold_pages = {page for _, boxes in visual_alternatives for page, _ in boxes}
    ious = []
    recalls = []
    grounded = False
    for option, boxes in visual_alternatives:
        overlaps = [
            [
                _iou(box, pred_box) if page == pred_page else 0.0
                for pred_page, pred_box in predicted
            ]
            for page, box in boxes
        ]
        matched = _matched_count(overlaps, threshold)
        recalls.append(matched / len(boxes))
        ious.append(mean(max(row, default=0.0) for row in overlaps))
        grounded |= matched == len(boxes) and all(page in top for page, _, _ in option)
    recall = max(recalls)
    return {
        "region_hit": float(recall > 0),
        "mean_iou": max(ious),
        "visual_evidence_recall": recall,
        "grounding_page_precision": (
            len(predicted_pages & gold_pages) / len(predicted_pages)
            if predicted_pages
            else None
        ),
        "grounded_cer": float(grounded),
    }


def _rating(value: object) -> Rating | None:
    if value is not None and (type(value) is not int or value not in (0, 1, 2)):
        raise ValueError("Assessment ratings must be integers 0–2 or null")
    return cast(Rating | None, value)


def _ratings(value: object) -> tuple[Rating | None, ...]:
    if not isinstance(value, list):
        raise TypeError("Assessment ratings must be lists")
    return tuple(map(_rating, value))


def assessment_source(pred: Record) -> str | None:
    """Identify the provenance of a submitted evaluation."""
    assessment = pred.get("assessment")
    if assessment is None:
        return None
    if not isinstance(assessment, dict) or assessment.get("source") not in (
        "human",
        "llm",
    ):
        raise ValueError("Assessment must specify source='human' or source='llm'")
    return assessment["source"]


def llm_judge_config(preds: Sequence[Record]) -> dict[str, str] | None:
    """Validate that LLM assessments in one run use the same recorded judge."""
    configurations = set()
    for pred in preds:
        if assessment_source(pred) != "llm":
            continue
        assessment = pred["assessment"]
        if not any(key in assessment for key in JUDGE_FIELDS):
            configurations.add(None)
            continue
        values = tuple(assessment.get(key) for key in JUDGE_FIELDS)
        if not all(isinstance(value, str) and value.strip() for value in values):
            raise ValueError("LLM judge provenance must specify all four fields")
        configurations.add(values)
    if len(configurations) > 1:
        raise ValueError("LLM assessments from different judges cannot be combined")
    values = next(iter(configurations), None)
    return dict(zip(JUDGE_FIELDS, values, strict=True)) if values is not None else None


def _answer(row: Record, pred: Record) -> Scores:
    if assessment_source(pred) is None:
        return dict.fromkeys(ANSWER_METRICS)
    assessment = pred["assessment"]
    claims = []
    for claim in _list_of_records(assessment.get("claims", []), "claims"):
        cited = claim.get("cited")
        if type(cited) is not bool:
            raise ValueError("cited must be a boolean")
        citations = _ratings(claim.get("citation_correctness", []))
        if not cited and citations:
            raise ValueError("Citation ratings require cited=true")
        claims.append(
            ClaimReview(
                _rating(claim.get("correctness")),
                _rating(claim.get("faithfulness")),
                cited,
                citations,
            )
        )
    completeness = None
    if assessment.get("component_ratings") is not None:
        completeness = _ratings(assessment["component_ratings"])
        if len(completeness) != len(row.get("required_facts", [])):
            raise ValueError("Provide one component rating per required fact")
    clarification = _rating(assessment.get("clarification_quality"))
    abstention = _rating(assessment.get("abstention_quality"))
    result = score_answer(
        AnswerReview(
            claims=tuple(claims),
            component_ratings=completeness
            if completeness and None not in completeness
            else None,
            clarification_quality=clarification
            if row.get("task") == "clarification"
            else None,
            abstention_quality=abstention
            if row.get("task") == "insufficient_evidence"
            else None,
        )
    )
    faithfulness = [
        claim.faithfulness for claim in claims if claim.faithfulness is not None
    ]
    result["unsupported_claim_rate"] = (
        mean(rating < 2 for rating in faithfulness) if faithfulness else None
    )
    return result


def _measurements(pred: Record) -> Scores:
    result: Scores = {}
    for name in MEASUREMENTS:
        value = pred.get(name)
        if value is not None and (
            type(value) not in (int, float)
            or value < 0
            or not isfinite(value)
            or (name == "peak_rss_bytes" and type(value) is not int)
        ):
            raise ValueError(f"Invalid measured {name}: {value!r}")
        result[name] = float(value) if value is not None else None
    return result


def score(row: Record, pred: Record, k: int, *, iou_threshold: float = 0.5) -> Scores:
    """Score one aligned pair of records without inferring any generation judgments."""
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    if type(iou_threshold) not in (float, int) or not 0 < iou_threshold <= 1:
        raise ValueError("iou_threshold must belong to (0, 1]")
    if not isinstance(row.get("id"), str) or row["id"] != pred.get("id"):
        raise ValueError("A prediction must have the same ID as its benchmark question")
    evidence = _evidence(row)
    pages = [{page for page, _, _ in option} for option in evidence]
    page_hits, grounding = _retrieved_pages(pred)
    top = dict(list(page_hits.items())[:k])
    docs = _document_top(pred, page_hits, k)
    return {
        **_ranking(pages, top, docs, k),
        **_grounding(
            evidence,
            top,
            grounding and row.get("visual_required") is not False,
            iou_threshold,
        ),
        **_answer(row, pred),
        **_measurements(pred),
    }


def score_at_cutoffs(row: Record, pred: Record) -> Scores:
    """Flatten the ranked and grounding metrics and include other scores once."""
    values: Scores = {}
    for k in CUTOFFS:
        scores = score(row, pred, k)
        values.update(
            {
                f"{name}@{k}": scores[name]
                for name in (*RANK_METRICS, *GROUNDING_METRICS)
            }
        )
    values.update({name: scores[name] for name in (*ANSWER_METRICS, *MEASUREMENTS)})
    return values
