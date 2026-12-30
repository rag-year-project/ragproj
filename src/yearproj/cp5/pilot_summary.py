"""Publish small reproducibility records. Never include the page pixels or weights."""

import argparse
import gzip
import json
from collections import Counter
from math import ceil
from pathlib import Path
from statistics import median

from .inputs import encode, fingerprint, read, write


def collect(root: Path, output: Path):
    output.mkdir(parents=True, exist_ok=False)
    trials = []
    overview = {}
    for prefix, variants in [
        ("gen", ("A", "B", "C")),
        ("gpu", ("A", "B", "C")),
        ("v3", ("A", "B", "C", "D1", "D2", "E")),
    ]:
        control = None
        for variant in variants:
            run = f"{prefix}-{variant}"
            path = root / run
            config = json.loads((path / "config.json").read_bytes())
            traces = read(path / "trace.jsonl")
            if [r["id"] for r in traces] != config["ids"] or config[
                "configuration"
            ] != "pilot":
                raise ValueError(f"Incomplete pilot {run}")
            params = dict(config["parameters"])
            params.setdefault("include_regions", False)
            condition = fingerprint(
                [
                    params,
                    config["model"],
                    config["revision"],
                    config["prompt_sha256"],
                    config["seed"],
                    config["ids"],
                ]
            )
            if control and condition != control:
                raise ValueError(f"Different generation controls in {run}")
            control = condition
            trials.append({"run": run, "config": config, "traces": traces})
            times = [r["pipeline_ms"] for r in traces]
            overview[run] = {
                "n": len(times),
                "statuses": dict(Counter(r["status"] for r in traces)),
                "context_to_validation_ms_p50": median(times),
                "context_to_validation_ms_p95": sorted(times)[
                    ceil(0.95 * len(times)) - 1
                ],
                "server_memory": (path / "memory.txt").read_text().splitlines(),
            }
    (output / "traces.json.gz").write_bytes(
        gzip.compress(encode(trials).encode(), mtime=0)
    )
    (output / "summary.json").write_text(
        json.dumps(overview, indent=2) + "\n", encoding="utf-8"
    )
    write(
        output / "answers.jsonl",
        (
            {
                "run": t["run"],
                **{k: r[k] for k in ("id", "status", "answer", "pipeline_ms")},
                "issues": r.get("validation", {}).get("errors", []),
                "error": r.get("error"),
                "pages": [
                    [e["doc_id"], e["page_num"], e["kind"]]
                    for e in r.get("evidence", [])
                ],
            }
            for t in trials
            if t["run"].startswith("v3-")
            for r in t["traces"]
        ),
    )
    for model in ("colpali", "colqwen", "colpali-plus", "colqwen-plus"):
        for filename in ("config.json", "profile.json", "hits.jsonl"):
            (output / f"{model}-{filename}").write_bytes(
                (root / model / filename).read_bytes()
            )
    (output / "scores.json").write_bytes((root / "pilot/scores.json").read_bytes())
    region = root / "regions-colqwen"
    (output / "region.json").write_text(
        encode(
            {
                "profile": json.loads((region / "profile.json").read_bytes()),
                "runs": {
                    k: read(region / k / "predictions.jsonl")
                    for k in ("page", "region", "rerank")
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    collect(args.root, args.output)
