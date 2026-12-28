"""Export performance and error summaries from aligned CP5 records."""

import csv
import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from html import escape
from math import ceil, fsum
from pathlib import Path
from statistics import median
from typing import Any

from yearproj.cp5.metrics import (
    ANSWER_METRICS,
    MEASUREMENTS,
    Record,
    Scores,
    assessment_source,
    llm_judge_config,
    score_at_cutoffs,
)

GROUP_FIELDS = ("task", "difficulty", "modality", "status", "split")


def aligned_scores(rows: Sequence[Record], preds: Sequence[Record]) -> list[Scores]:
    """Validate order, cardinality, and uniqueness of question/prediction pairs."""
    identifiers = [row.get("id") for row in rows]
    if any(not isinstance(key, str) or not key for key in identifiers):
        raise ValueError("Expected a non-empty ID on every question")
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Duplicate benchmark question IDs")
    if len(rows) != len(preds):
        raise ValueError("Predictions and benchmark must contain the same questions")
    return [score_at_cutoffs(row, pred) for row, pred in zip(rows, preds, strict=True)]


def _metric_summary(name: str, values: list[float], count: int) -> Record:
    n = len(values)
    total = fsum(values)
    result: Record = {
        "n": n,
        "missing": count - n,
        "mean": total / n if n else None,
        "sum": total if n else None,
    }
    if name in MEASUREMENTS:
        result["p50"] = median(values) if n else None
        result["p95"] = sorted(values)[ceil(0.95 * n) - 1] if n else None
    else:
        result["zero_count"] = values.count(0.0)
        result["full_score_count"] = values.count(1.0)
    return result


def _summarize(
    scores: list[Scores], preds: list[Record], judge_config: dict[str, str] | None
) -> Record:
    keys = list(scores[0]) if scores else []
    sources = [assessment_source(pred) for pred in preds]
    metrics = {
        key: _metric_summary(
            key,
            [score for row in scores if (score := row[key]) is not None],
            len(scores),
        )
        for key in keys
        if key not in ANSWER_METRICS
    }
    generation = {}
    for source in sorted({source for source in sources if source is not None}):
        selected = [s for s, tag in zip(scores, sources, strict=True) if tag == source]
        generation[source] = {
            "questions": len(selected),
            "metrics": {
                key: _metric_summary(
                    key,
                    [score for row in selected if (score := row[key]) is not None],
                    len(selected),
                )
                for key in ANSWER_METRICS
            },
        }
        if source == "llm":
            generation[source]["judge"] = judge_config
    return {
        "questions": len(scores),
        "document_rank_source": dict(
            Counter(
                "explicit" if "document_hits" in pred else "from_pages"
                for pred in preds
            )
        ),
        "metrics": metrics,
        "generation_by_source": generation,
        "no_assessment": sources.count(None),
    }


def _error_labels(scores: Scores) -> list[str]:
    labels = []
    if scores["document_recall@10"] == 0:
        labels.append("document_miss@10")
    elif (document_recall := scores["document_recall@10"]) is not None and (
        document_recall < 1
    ):
        labels.append("incomplete_documents@10")
    if scores["recall@10"] == 0:
        labels.append("page_miss@10")
    elif scores["cer@10"] == 0:
        labels.append("incomplete_pages@10")
    if scores["cer@10"] == 1 and scores["grounded_cer@10"] == 0:
        labels.append("incomplete_grounding_with_complete_pages@10")
    thresholds = {
        "answer_correctness": "answer_correctness_below_full",
        "answer_completeness": "required_facts_incomplete",
        "citation_correctness": "citation_correctness_below_full",
        "citation_coverage": "missing_claim_citations",
        "clarification_quality": "clarification_quality_below_full",
        "abstention_quality": "abstention_quality_below_full",
    }
    for key, label in thresholds.items():
        value = scores[key]
        if value is not None and value < 1:
            labels.append(label)
    if scores["unsupported_claim_rate"]:
        labels.append("unsupported_claims")
    return labels


def _chart(summary: Record, target: Path) -> None:
    names = (
        "recall@1",
        "recall@5",
        "recall@10",
        "precision@10",
        "mrr@10",
        "ndcg@10",
        "document_recall@10",
        "cer@10",
        "visual_evidence_recall@10",
        "grounded_cer@10",
    )
    series = [
        (name, values["mean"], values["n"])
        for name in names
        if (values := summary["metrics"].get(name)) and values["n"]
    ]
    height = 64 + max(len(series), 1) * 29
    parts = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="650" height="{height}" '
            f'viewBox="0 0 650 {height}" role="img">'
        ),
        "<title>CP5 retrieval and grounding means (scale 0–1)</title>",
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="system-ui, sans-serif" fill="#172337" font-size="13">',
        '<text x="15" y="26" font-size="16">CP5 retrieval and grounding means (scale 0–1)</text>',
    ]
    for i, (name, value, count) in enumerate(series):
        y = 52 + i * 29
        parts.extend(
            [
                f'<text x="15" y="{y + 13}">{escape(name)}</text>',
                f'<rect x="215" y="{y}" width="275" height="17" rx="2" fill="#e1e9f1"/>',
                f'<rect x="215" y="{y}" width="{275 * value:.2f}" height="17" rx="2" fill="#236887"/>',
                f'<text x="505" y="{y + 13}">{value:.3f} (n={count})</text>',
            ]
        )
    if not series:
        parts.append(
            '<text x="15" y="64">No scored retrieval or grounding records.</text>'
        )
    parts.extend(["</g>", "</svg>"])
    target.write_text("\n".join(parts) + "\n", encoding="utf-8")


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def report(
    rows: list[Record],
    preds: list[Record],
    output: Path,
    *,
    pages: set[tuple[str, int]] | None = None,
) -> Record:
    """Write JSON summaries, question-level CSV, error JSON, and a standalone SVG."""
    scored = aligned_scores(rows, preds)
    judge_config = llm_judge_config(preds)
    by_field = {}
    for field in GROUP_FIELDS:
        indices = defaultdict(list)
        for i, row in enumerate(rows):
            indices[str(row.get(field) or "unknown")].append(i)
        by_field[field] = {
            label: _summarize(
                [scored[i] for i in group], [preds[i] for i in group], judge_config
            )
            for label, group in sorted(indices.items())
        }
    summary = {"overall": _summarize(scored, preds, judge_config), "by": by_field}
    errors = []
    for row, pred, scores in zip(rows, preds, scored, strict=True):
        labels = _error_labels(scores)
        groups = row.get("evidence_sets", [])
        if (
            groups
            and pages is not None
            and not any(
                all((e["doc_id"], e["page_num"]) in pages for e in group)
                for group in groups
            )
        ):
            labels.append("outside_index")
        if (
            groups
            and "scope" in pred
            and not any(
                all(e["doc_id"] in pred["scope"] for e in group) for group in groups
            )
        ):
            labels.append("outside_scope")
        if labels:
            errors.append(
                {
                    "id": row["id"],
                    "labels": labels,
                    "assessment_source": assessment_source(pred),
                }
            )
    summary["error_counts"] = dict(
        Counter(label for entry in errors for label in entry["labels"])
    )
    output.mkdir(parents=True, exist_ok=True)
    _write_json(output / "summary.json", summary)
    _write_json(output / "errors.json", errors)
    with (output / "per_question.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        metric_names = list(scored[0]) if scored else []
        writer = csv.DictWriter(
            stream, fieldnames=["id", *GROUP_FIELDS, "assessment_source", *metric_names]
        )
        writer.writeheader()
        for row, pred, scores in zip(rows, preds, scored, strict=True):
            writer.writerow(
                {
                    "id": row["id"],
                    **{field: row.get(field) for field in GROUP_FIELDS},
                    "assessment_source": assessment_source(pred),
                    **scores,
                }
            )
    _chart(summary["overall"], output / "metrics.svg")
    return summary
