"""Verify the published GPU judge inputs, denominators, paired context and evidence keys."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from evaluate_rag_answers import METRICS, case_id, metric_plan, read_jsonl

COMMIT = "4ece91c74c5e90a222ca978065d6f27c78124134"
BANK = Path("data/meta/benchmark_pilot_v1/development_validation.jsonl")
PUBLISHED = Path("reports/rag_gpu_iteration")
CHECKS = {
    "PB-L001": "MAN-59 p20 has the porous matte ceramic and heating/cleaning passage; p19 is absent. A missing page group does not rule out support for the claims actually in p20.",
    "PB-L003": "MAN-61 p6–7 are absent and no MAN-61 fragment is present. The source list concerns other devices. Absence of microwave mode in the intended oven cannot be established from those fragments.",
    "PB-L004": "Partial expected answer. No specially reviewed resolvable reference was supplied.",
    "PB-L020": "MAN-39 p6 (Placement of Oven) is absent along with all MAN-39 fragments. Other devices' installation instructions do not support the Panasonic model-specific clearances.",
    "PB-L038": "MAN-28 p36 is present, including the drain failure row. A pass is plausible after checking the retained fragment and applicable model.",
    "PB-L048": "MAN-34 p8 figure required; the archived judge received text only.",
    "PB-L096": "MAN-68 p35 is present and contains the Clean procedure, including steps, auto-stop and the post-cleaning handling of milk.",
    "PB-L097": "MAN-69 p20/p109 absent. MAN-71 p15 and MAN-63 p33 contain similar numerical values. A numerical match does not demonstrate scope for this device. For Russian MAN-69 the My procedure is on p19 and the table on p20.",
}


def digest_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(value) -> str:
    """Canonical UTF-8 JSON SHA-256. Array order is intentionally preserved."""
    encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def pages_of(group: list[dict]) -> set[tuple[str, int]]:
    return {(item["doc_id"], item["page_num"]) for item in group}


def audit(root: Path) -> dict:
    """Apply the pinned judge applicability policy and compare exact paired inputs."""
    folder = root / PUBLISHED
    rows = read_jsonl(folder / "judge_input.jsonl")
    results = json.loads((folder / "judge_metrics.json").read_bytes())
    bank = {row["id"]: row for row in read_jsonl(root / BANK)}
    report_cases = {case_id(row): row for row in results["questions"]}
    assert results["input_sha256"] == digest_file(folder / "judge_input.jsonl")
    assert len(rows) == len(report_cases) == results["input_rows"] == 16
    original = {}
    for source in sorted((folder / "runs").rglob("working.jsonl")):
        for archived in read_jsonl(source):
            original[case_id(archived)] = archived
    by_id = defaultdict(list)
    by_model = defaultdict(list)
    for row in rows:
        key = case_id(row)
        row_id, model = row["q_id"], row["model"]
        archived = original[key]
        assert all(
            row[field] == archived[field]
            for field in ("question", "contexts", "context_pages", "reference_answer")
        )
        assert row["reference_answer"] == bank[row_id]["reference_answer"]
        assert row["expected_outcome"] == bank[row_id]["outcome"]
        saved = report_cases[key]["metrics"]
        plan = metric_plan(row)
        for metric, args in plan.items():
            if isinstance(args, str):
                assert (
                    saved[metric]["value"] is None and saved[metric]["reason"] == args
                )
            else:
                assert (
                    saved[metric]["value"] is not None
                    and saved[metric]["reason"] is None
                )
        selected = {tuple(page) for page in row["context_pages"]}
        evidence_pages = [pages_of(group) for group in bank[row_id]["evidence_sets"]]
        full_group = any(group <= selected for group in evidence_pages)
        entry = {
            "q_id": row_id,
            "model": model,
            "context_fragments": len(row["contexts"]),
            "context_sha256": digest(row["contexts"]),
            "reference_sha256": digest(row["reference_answer"]),
            "context_metrics_input_sha256": digest(
                [row["question"], row["reference_answer"], row["contexts"]]
            ),
            "context_pages": row["context_pages"],
            "labeled_page_groups": [sorted(group) for group in evidence_pages],
            "full_labeled_page_group": full_group,
            "metrics": {
                metric: {field: score[field] for field in ("value", "reason")}
                for metric, score in saved.items()
            },
        }
        by_id[row_id].append(entry)
        by_model[model].append(entry)

    paired = []
    for row_id, entries in sorted(by_id.items()):
        first, second = entries
        paired.append(
            {
                "q_id": row_id,
                "identical_ordered_context": first["context_sha256"]
                == second["context_sha256"],
                "identical_ordered_pages": first["context_pages"]
                == second["context_pages"],
                "identical_reference": first["reference_sha256"]
                == second["reference_sha256"],
                "identical_context_metrics_input": first["context_metrics_input_sha256"]
                == second["context_metrics_input_sha256"],
                "case_evidence_note": CHECKS[row_id],
                "per_model": entries,
            }
        )
    model_summary = []
    for model, entries in sorted(by_model.items()):
        measures = {}
        for metric in METRICS:
            present = [
                entry
                for entry in entries
                if entry["metrics"][metric]["value"] is not None
            ]
            excluded = [
                entry for entry in entries if entry["metrics"][metric]["value"] is None
            ]
            measures[metric] = {
                "mean": mean(entry["metrics"][metric]["value"] for entry in present)
                if present
                else None,
                "n": len(present),
                "q_ids": [entry["q_id"] for entry in present],
                "full_labeled_page_groups_among_measured": sum(
                    entry["full_labeled_page_group"] for entry in present
                ),
                "exclusions": dict(
                    Counter(entry["metrics"][metric]["reason"] for entry in excluded)
                ),
                "excluded_q_ids": {
                    entry["q_id"]: entry["metrics"][metric]["reason"]
                    for entry in excluded
                },
            }
        model_summary.append(
            {
                "model": model,
                "rows": len(entries),
                "full_labeled_page_groups": sum(
                    entry["full_labeled_page_group"] for entry in entries
                ),
                "metrics": measures,
            }
        )
    return {
        "scope": "published_gpu_diagnostic_open_development_only",
        "commit": COMMIT,
        "historical_sha256": {
            str(path.relative_to(root)): digest_file(path)
            for path in (
                folder / "judge_input.jsonl",
                folder / "judge_metrics.json",
                folder / "judge_gemma_calibration.json",
                root / BANK,
            )
        },
        "judge": results["ragas"],
        "denominators": model_summary,
        "paired_context_audit": paired,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.project)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
