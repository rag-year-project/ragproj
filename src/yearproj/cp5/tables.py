"""Выгрузить компактные таблицы фактических прогонов без ответов и изображений."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .inputs import MANIFEST, write
from .metrics import score_at_cutoffs
from .protocol import load, paired


def tables(paths: list[Path], output: Path, *, contrasts: bool = False) -> None:
    if len({p.name for p in paths}) != len(paths):
        raise ValueError("Имена каталогов прогонов должны быть уникальны")
    manifests = []
    documents = {d["doc_id"]: d for d in json.loads(MANIFEST.read_bytes())}
    runs = {}
    output.mkdir(parents=True, exist_ok=False)
    with (
        (output / "scores.csv").open("x", encoding="utf-8", newline="") as scores,
        (output / "ranks.csv").open("x", encoding="utf-8", newline="") as ranks,
    ):
        aggregate, detail = csv.writer(scores), csv.writer(ranks)
        columns = ["bank", "mode", "pool", "method", "configuration", "source", "run"]
        metrics = [
            "cer@1",
            "cer@5",
            "cer@10",
            "recall@1",
            "recall@5",
            "recall@10",
            "mrr@10",
            "precision@10",
            "ndcg@10",
            "document_recall@5",
        ]
        aggregate.writerow(
            [*columns, "slice", "group", "questions", "scored", "complete@10", *metrics]
        )
        detail.writerow(
            [
                *columns,
                "id",
                "doc_in_scope",
                "complete@10",
                "top10",
                "document_top10",
                "retrieval_ms",
            ]
        )
        for path in paths:
            meta, rows, preds = load(path)
            run = meta["system"]
            manifests.append({"run": path.name, **meta})
            if contrasts:
                key = (meta["bank"], meta["controls"]["mode"], run["method"])
                if key in runs or "generation" in run:
                    raise ValueError("Нужен один поиск на каждый метод, режим и набор")
                runs[key] = path
            prefix = [
                meta["bank"],
                meta["controls"]["mode"],
                meta["controls"]["pool"],
                run["method"],
                run["configuration"],
                run.get("source", "import"),
                path.name,
            ]
            groups = defaultdict(list)
            for row, pred in zip(rows, preds, strict=True):
                values = score_at_cutoffs(row, pred)
                groups["overall", "all"].append(values)
                doc = documents.get(row.get("doc_id"), {})
                for field in ("macro_category", "category"):
                    groups[field, doc.get(field) or "unknown"].append(values)
                for field in ("task", "difficulty", "modality", "visual_required"):
                    value = row.get(field)
                    groups[field, "unknown" if value is None else str(value)].append(
                        values
                    )
                pages = " ".join(f"{h['doc_id']}/{h['page_num']}" for h in pred["hits"])
                detail.writerow(
                    [
                        *prefix,
                        row["id"],
                        row["doc_id"] in pred["scope"],
                        values["cer@10"],
                        pages,
                        " ".join(pred.get("document_hits", [])[:10]),
                        pred.get("retrieval_ms"),
                    ]
                )
            for (field, label), items in sorted(groups.items()):
                known = [v for v in items if v["cer@10"] is not None]
                aggregate.writerow(
                    [
                        *prefix,
                        field,
                        label,
                        len(items),
                        len(known),
                        int(sum(v["cer@10"] for v in known)) if known else None,
                        *[
                            round(mean(v[k] for v in known), 6) if known else None
                            for k in metrics
                        ],
                    ]
                )
    write(output / "runs.jsonl", manifests)
    if contrasts:
        rows_out = []
        for (bank, mode, method), path in sorted(runs.items()):
            base = runs.get((bank, mode, "bm25"))
            if not base or method == "bm25" or (mode == "routed" and method == "tfidf"):
                continue
            result = paired(base, path)["comparison"]
            rows_out.append(
                {
                    "left": base.name,
                    "right": path.name,
                    "metric": "cer@10",
                    "seed": result["seed"],
                    "resamples": result["resamples"],
                    "confidence": result["confidence"],
                    **result["overall"]["metrics"]["cer@10"],
                }
            )
        if rows_out:
            with (output / "paired.csv").open("x", encoding="utf-8", newline="") as out:
                writer = csv.DictWriter(out, fieldnames=list(rows_out[0]))
                writer.writeheader()
                writer.writerows(rows_out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--contrasts", action="store_true", help="CER@10 против BM25")
    args = parser.parse_args()
    tables(args.runs, args.output, contrasts=args.contrasts)


if __name__ == "__main__":
    main()
