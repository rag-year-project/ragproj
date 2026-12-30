"""Paired question-level comparisons with clustered percentile bootstrap."""

from collections import defaultdict
from math import fsum

import numpy as np

from yearproj.cp5.metrics import (
    ANSWER_METRICS,
    Record,
    Scores,
    assessment_source,
    llm_judge_config,
)
from yearproj.cp5.reporting import GROUP_FIELDS, aligned_scores

type Cluster = tuple[str, str]
type PairedScores = tuple[Cluster, Scores, Scores, str | None, bool]


def _clusters(rows: list[Record]) -> list[Cluster]:
    """Keep questions connected by any evidence PDF in the same cluster."""
    roots: dict[str, str] = {}

    def find(doc: str) -> str:
        roots.setdefault(doc, doc)
        while roots[doc] != doc:
            roots[doc] = roots[roots[doc]]
            doc = roots[doc]
        return doc

    anchors = []
    for row in rows:
        docs = {
            entry["doc_id"]
            for option in row.get("evidence_sets", [])
            for entry in option
        }
        if row.get("doc_id"):
            docs.add(row["doc_id"])
        ordered = sorted(docs)
        anchors.append(ordered[0] if ordered else None)
        if ordered:
            anchor = find(ordered[0])
            for other in ordered[1:]:
                roots[find(other)] = anchor
    return [
        ("pdf_component", find(anchor)) if anchor else ("question", row["id"])
        for row, anchor in zip(rows, anchors, strict=True)
    ]


def _bootstrap(
    pairs: list[tuple[Cluster, float, float]],
    *,
    seed: int,
    n_boot: int,
    confidence: float,
) -> Record:
    """Compute a percentile interval for the question-weighted mean of B minus A."""
    clusters = defaultdict(list)
    for group, left, right in pairs:
        clusters[group].append(right - left)
    n = len(pairs)
    a_sum = fsum(left for _, left, _ in pairs)
    b_sum = fsum(right for _, _, right in pairs)
    result: Record = {
        "n_pairs": n,
        "n_clusters": len(clusters),
        "a_sum": a_sum if n else None,
        "b_sum": b_sum if n else None,
        "a_mean": a_sum / n if n else None,
        "b_mean": b_sum / n if n else None,
        "delta": fsum(right - left for _, left, right in pairs) / n if n else None,
        "ci_low": None,
        "ci_high": None,
    }
    if len(clusters) < 2:
        return result
    grouped = [clusters[key] for key in sorted(clusters)]
    sums = np.array([fsum(group) for group in grouped])
    sizes = np.array([len(group) for group in grouped])
    rng = np.random.default_rng(seed)
    # Bound temporary matrix size when the number of PDFs is large.
    batch_size = max(1, min(n_boot, 65_536 // len(clusters)))
    replicates = np.empty(n_boot)
    for start in range(0, n_boot, batch_size):
        length = min(batch_size, n_boot - start)
        sampled = rng.integers(len(clusters), size=(length, len(clusters)))
        replicates[start : start + length] = sums[sampled].sum(axis=1) / sizes[
            sampled
        ].sum(axis=1)
    alpha = (1 - confidence) / 2
    low, high = np.quantile(replicates, (alpha, 1 - alpha))
    result.update(ci_low=float(low), ci_high=float(high))
    return result


def _compare_group(
    indices: list[int],
    prepared: list[PairedScores],
    *,
    seed: int,
    n_boot: int,
    confidence: float,
) -> Record:
    entries = [prepared[i] for i in indices]
    metrics = list(prepared[0][1]) if prepared else []
    generation_sources = sorted(
        {source for _, _, _, source, _ in entries if source is not None}
    )

    def compare_metric(key: str, source: str | None = None) -> Record:
        pairs = [
            (cluster, left_value, right_value)
            for cluster, left, right, linked_source, same_doc_rank_source in entries
            if (source is None or linked_source == source)
            and (not key.startswith("document_recall@") or same_doc_rank_source)
            and (left_value := left[key]) is not None
            and (right_value := right[key]) is not None
        ]
        return _bootstrap(pairs, seed=seed, n_boot=n_boot, confidence=confidence)

    return {
        "questions": len(entries),
        "metrics": {
            key: compare_metric(key) for key in metrics if key not in ANSWER_METRICS
        },
        "generation_by_source": {
            source: {key: compare_metric(key, source) for key in ANSWER_METRICS}
            for source in generation_sources
        },
        "without_matching_assessment_source": sum(
            source is None for _, _, _, source, _ in entries
        ),
        "without_matching_document_rank_source": sum(
            not same_source for _, _, _, _, same_source in entries
        ),
    }


def compare(
    rows: list[Record],
    preds_a: list[Record],
    preds_b: list[Record],
    seed: int = 42,
    *,
    n_boot: int = 2000,
    confidence: float = 0.95,
) -> Record:
    """Compare configurations on aligned IDs and jointly scored questions."""
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if type(n_boot) is not int or n_boot < 1:
        raise ValueError("n_boot must be a positive integer")
    if type(confidence) not in (int, float) or not 0 < confidence < 1:
        raise ValueError("confidence must belong to (0, 1)")
    scores_a = aligned_scores(rows, preds_a)
    scores_b = aligned_scores(rows, preds_b)
    judge_a = llm_judge_config(preds_a)
    judge_b = llm_judge_config(preds_b)
    clusters = _clusters(rows)
    sources = []
    same_doc_rank_sources = []
    for pred_a, pred_b in zip(preds_a, preds_b, strict=True):
        source_a, source_b = assessment_source(pred_a), assessment_source(pred_b)
        sources.append(source_a if source_a == source_b else None)
        same_doc_rank_sources.append(
            ("document_hits" in pred_a) == ("document_hits" in pred_b)
        )
    if "llm" in sources and judge_a != judge_b:
        raise ValueError("Paired LLM assessments require identical judge provenance")
    prepared = list(
        zip(clusters, scores_a, scores_b, sources, same_doc_rank_sources, strict=True)
    )

    def summarize(indices: list[int]) -> Record:
        return _compare_group(
            indices, prepared, seed=seed, n_boot=n_boot, confidence=confidence
        )

    by_field = {}
    for field in GROUP_FIELDS:
        groups = defaultdict(list)
        for i, row in enumerate(rows):
            groups[str(row.get(field) or "unknown")].append(i)
        by_field[field] = {
            label: summarize(indices) for label, indices in sorted(groups.items())
        }
    return {
        "method": "paired PDF-cluster percentile bootstrap, question-weighted B minus A",
        "seed": seed,
        "resamples": n_boot,
        "confidence": confidence,
        "llm_judge": judge_a if "llm" in sources else None,
        "overall": summarize(list(range(len(rows)))),
        "by": by_field,
    }
