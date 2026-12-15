"""Compare prepared corpus variants with the pinned lexical evaluator."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

from yearproj.corpus_release_audit import materialize

ROOT = Path(__file__).resolve().parents[1]
LEXICAL_REV = "8828a9335b459976b0bc105b70f3d920fb895dd5"


def git_blob(path):
    return subprocess.check_output(
        ["git", "show", f"{LEXICAL_REV}:{path}"],
        cwd=ROOT,
    )


def compare(args):
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=args.worktree,
        text=True,
    ).strip()
    if revision != LEXICAL_REV:
        raise ValueError(f"Prepare the evaluator worktree at {LEXICAL_REV}")
    python = args.worktree / ".venv/Scripts/python.exe"
    data = ROOT / "data/jsons"
    release = data / "v2"
    if args.output.resolve().is_relative_to(data.resolve()):
        raise ValueError("Use a scratch directory for the raw evaluator runs.")
    args.output.mkdir(parents=True, exist_ok=True)
    pilot = args.output / "pilot.csv"
    pilot.write_bytes(git_blob("data/meta/lexical_pilot/extended.csv"))
    variant = args.output / "v2_1"
    materialize(data, "v2_1", variant)
    corpora = {
        "base": ROOT / "data/jsons/v2/corpus_pages.jsonl",
        "metadata_prefix": variant / "corpus_pages_contextual.jsonl",
    }
    env = {
        **os.environ,
        **dict.fromkeys(
            (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "BLIS_NUM_THREADS",
            ),
            "1",
        ),
    }
    summary = {}
    for dataset, csv_path in {"pilot": pilot, "holdout": args.holdout}.items():
        source_bytes = csv_path.read_bytes()
        summary[dataset] = {
            "benchmark_sha256": hashlib.sha256(source_bytes).hexdigest(),
            "runs": {},
        }
        for method, path in corpora.items():
            output = args.output / f"{dataset}_{method}.json"
            subprocess.run(
                [
                    str(python),
                    "-I",
                    "-B",
                    "-m",
                    "yearproj.evaluation.retrieval_evaluation",
                    "--manifest",
                    str(release / "corpus_manifest.json"),
                    "--pages",
                    str(path),
                    "--benchmark",
                    str(csv_path),
                    "--output",
                    str(output),
                    "--top-k",
                    "10",
                    "--score-confirmed",
                    "--code-revision",
                    LEXICAL_REV,
                    "--corpus-revision",
                    "2.0.0" if method == "base" else "2.1.0-candidate",
                ],
                cwd=ROOT,
                env=env,
                check=True,
            )
            result = json.loads(output.read_text(encoding="utf-8"))
            summary[dataset]["runs"][method] = {
                "hashes": result["hashes"],
                "models": {
                    name: {
                        **record["summary"],
                        "full_misses_at_10": sum(
                            query["metrics"]["recall_at_10"] == 0
                            for query in record["queries"]
                            if query["metrics"] is not None
                        ),
                        "per_query": {
                            query["q_id"]: query["metrics"]
                            for query in record["queries"]
                            if query["metrics"] is not None
                        },
                    }
                    for name, record in result["models"].items()
                },
            }
    (args.output / "summary.json").write_text(
        json.dumps(
            {"code_revision": LEXICAL_REV, "datasets": summary},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worktree", type=Path, default=ROOT / ".tmp/lexical-v2")
    parser.add_argument(
        "--holdout", type=Path, default=ROOT / "data/meta/retrieval_v2_holdout.csv"
    )
    parser.add_argument("--output", type=Path, default=ROOT / ".tmp/context-comparison")
    compare(parser.parse_args())


if __name__ == "__main__":
    main()
