"""Пересчитать архив или внешний ранжированный набор без запуска ретривера."""

import argparse
import gzip
import json
from pathlib import Path

from yearproj.evaluation.benchmark_csv import load_benchmark
from yearproj.evaluation.evaluation_pipeline import (
    EvidenceGroup,
    GoldQuestion,
    PageJudgment,
    RankedRun,
    evaluate,
)
from yearproj.retrieval.retrieval_contract import RankedHit


def _key(row: dict) -> tuple[str, int]:
    """Прочитать физический ключ независимо от page_id и чанка."""
    return row["doc_id"], row["page_num"]


def _predictions(path: Path, family: str, run_name: str, scenario: str, sample: str) -> list[RankedRun]:
    """Принять архивные поля и общий контракт doc/page/chunk."""
    open_source = gzip.open if path.suffix == ".gz" else open
    output = []
    with open_source(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if any(requested and row.get(field) != requested for field, requested in (
                ("family", family), ("run", run_name), ("scenario", scenario), ("sample", sample)
            )):
                continue
            hits = tuple(RankedHit(*_key(hit), hit.get("raw_score", hit.get("score")),
                                   hit.get("page_id"), hit.get("chunk_id"),
                                   hit.get("start_char", hit.get("start")),
                                   hit.get("end_char", hit.get("end")), hit.get("kind", "page_text"))
                         for hit in row.get("hits", row.get("pages", [])))
            manuals = row.get("manuals")
            area = row.get("effective_page_scope")
            latency = row.get("latency_ms")
            if latency is None and row.get("stage1_ns") is not None and row.get("stage2_ns") is not None:
                latency = (row["stage1_ns"] + row["stage2_ns"]) / 1e6
            output.append(RankedRun(
                str(row["q_id"]), hits, tuple(m if isinstance(m, str) else m["doc_id"] for m in manuals)
                if manuals is not None else None, frozenset(area) if area is not None else None,
                latency, row.get("oracle", False),
            ))
    return output


def _gold(dataset: dict, answers: dict, *, draft: bool) -> list[GoldQuestion]:
    """Сохранять ожидающие ревью группы с неизвестной разрешимостью."""
    answer_rows = {str(row["q_id"]): row for row in answers.get("answers", [])}
    accepted = {"confirmed", "proposed"} if draft else {"confirmed"}
    output = []
    for row in dataset["questions"]:
        q_id = str(row["q_id"])
        components = answer_rows.get(q_id, {}).get("components")
        groups = tuple(EvidenceGroup(
            g["component_id"], tuple(frozenset((doc, page) for doc, page in keys)
                                     for keys in g["alternatives"]),
            g["answerable"] if g.get("status") in accepted else None,
            g.get("required", True),
        ) for g in components) if components is not None else None
        output.append(GoldQuestion(
            q_id, tuple(PageJudgment(_key(j), j.get("grade"), j["status"]) for j in row["judgments"]),
            groups, frozenset(row["relevant_docs"]) if row.get("relevant_docs") else None,
            row.get("answer_type", ""), row.get("graded", False), dataset.get("minimum_relevance", 2),
            interchangeable_pages=tuple(tuple((doc, page) for doc, page in keys)
                                        for keys in row.get("interchangeable_pages", ())),
        ))
    return output


def main() -> None:
    """Оценить один явно заданный набор; независимые суждения требуют утверждения."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("predictions", "gold", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("answers", "manifest", "index-stats", "page-corpus"):
        parser.add_argument(f"--{name}", type=Path)
    for name in ("family", "run", "scenario", "sample"):
        parser.add_argument(f"--{name}", default="")
    parser.add_argument("--allow-proposed", action="store_true")
    parser.add_argument("--oracle", action="store_true")
    parser.add_argument("--split", choices=("train", "validation", "test"), default="")
    parser.add_argument("--annotated-only", action="store_true")
    args = parser.parse_args()
    if args.gold.suffix.lower() == ".csv":
        if args.answers:
            parser.error("Группы benchmark.csv уже заданы семантикой target/alternative")
        page_ids = None
        if args.page_corpus:
            with args.page_corpus.open(encoding="utf-8") as source:
                page_ids = {_key(row): row["page_id"] for line in source if (row := json.loads(line))}
        gold = load_benchmark(args.gold, draft=args.allow_proposed, split=args.split,
                              annotated_only=args.annotated_only, page_ids=page_ids)
        version = args.gold.name
    else:
        if args.split or args.annotated_only or args.page_corpus:
            parser.error("Параметры CSV требуют benchmark.csv")
        dataset = json.loads(args.gold.read_bytes())
        if dataset.get("independent") and (dataset.get("status") != "approved" or args.allow_proposed):
            parser.error("Независимая оценка требует утверждённого эталона")
        answers = json.loads(args.answers.read_bytes()) if args.answers else {}
        gold = _gold(dataset, answers, draft=args.allow_proposed)
        version = dataset["version"]
    docs = {doc["doc_id"]: doc for doc in json.loads(args.manifest.read_bytes())} if args.manifest else None
    rank = _predictions(args.predictions, args.family, args.run, args.scenario, args.sample)
    report = evaluate(rank, gold,
                      allow_proposed=args.allow_proposed, oracle=args.oracle, documents=docs,
                      index_stats=json.loads(args.index_stats.read_bytes()) if args.index_stats else None)
    report["gold_version"] = version
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
