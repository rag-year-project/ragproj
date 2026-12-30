"""Re-score the nine pinned visual-development rankings under the integrated lock."""

import argparse
import gzip
import json
from pathlib import Path
from statistics import mean

from .inputs import ROOT, bank, digest, fingerprint, read
from .metrics import score_at_cutoffs
from .protocol import VISUAL, controls, export, save, visual_pages


def replay(root: Path, source: Path | None = None) -> dict:
    rows = bank("visual")
    pages = visual_pages()
    runs = read(ROOT / "reports/cp5/tables/runs.jsonl")
    archive = (
        {}
        if source
        else json.loads(
            gzip.decompress((ROOT / "reports/cp5/final/rankings.json.gz").read_bytes())
        )
    )
    result = {
        "visual_manifest": digest(VISUAL / "visual_manifest.json"),
        "pages": len(pages),
        "common": sum(p["text_indexable"] for p in pages.values()),
        "pdfs": len({p["doc_id"] for p in pages.values()}),
        "questions": len(rows),
        "visual_required": sum(r["visual_required"] for r in rows),
        "evidence": sum(len(s) for r in rows for s in r["evidence_sets"]),
        "question_pdfs": len({r["doc_id"] for r in rows}),
        "runs": {},
    }
    for pin in runs:
        if pin["bank"] != "visual":
            continue
        name = pin["run"]
        mode = pin["controls"]["mode"]
        preds = read(source / name / "predictions.jsonl") if source else archive[name]
        expected = controls(rows, mode)
        expected["lock"] = pin["controls"]["lock"]
        if expected != pin["controls"] or fingerprint(preds) != pin["predictions"]:
            raise ValueError(f"Unverified archive: {name}")
        system = dict(
            pin["system"], source="pinned_replay", original_lock=expected["lock"]
        )
        save(root / name, "visual", rows, preds, mode, system)
        scores = [score_at_cutoffs(r, p) for r, p in zip(rows, preds, strict=True)]
        metrics = {
            k: mean(s[k] for s in scores)
            for k in scores[0]
            if k.startswith(("cer@", "recall@", "ndcg@", "mrr@", "document_recall@"))
        }
        latency = json.loads((root / name / "summary.json").read_bytes())["overall"][
            "metrics"
        ]["retrieval_ms"]
        result["runs"][name] = dict(
            predictions=pin["predictions"],
            **metrics,
            complete=sum(s["cer@10"] for s in scores),
            archived_ms_p50_p95=[latency["p50"], latency["p95"]],
        )
        if system["method"] == "bm25":
            for pool in ["common", "rendered"]:
                export(root / name, root / f"{mode}-{pool}", None, pool)
    if len(result["runs"]) != 9:
        raise ValueError("Expected nine visual development runs")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path)
    opts = parser.parse_args()
    summary = replay(opts.output, opts.source)
    (opts.output / "baseline.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
