"""Отдельные диагностические прогоны Oracle и генерации без контекста."""

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from evaluate_checkpoint3 import _gold
from regrade_lexical_pilot import _approved_gold
from run_text_rag import _run, focused_schema

from yearproj.context_builder import ContextBuilder
from yearproj.rag_extract import CHOICE_SCHEMA, CitedExtractGenerator
from yearproj.rag_generation import GeneratorError, LlamaCppGenerator
from yearproj.rag_pipeline import RAGPipeline
from yearproj.rag_retrieval import RetrievalRun
from yearproj.retrieval_contract import RankedHit
from yearproj.staged_retrieval import Query


class Oracle:
    """Проверенные страницы групп, выбранные без доступа к тексту ответа."""

    method = "oracle"

    def __init__(self, groups) -> None:
        keys = dict.fromkeys(
            key
            for group in groups
            if group.required and group.answerable and group.alternatives
            for key in sorted(group.alternatives[0])
        )
        self.hits = tuple(RankedHit(doc, page, 1.0) for doc, page in keys)

    def search(self, query: Query, top_k: int = 10) -> RetrievalRun:
        docs = tuple(dict.fromkeys(hit.doc_id for hit in self.hits))
        return RetrievalRun(self.hits[:top_k], docs, frozenset(docs), "", "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", choices=("oracle", "no-context"))
    parser.add_argument("--q-id", required=True)
    parser.add_argument("--chunks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--url", default="http://127.0.0.1:18082")
    parser.add_argument("--model", default="qwen2.5-1.5b-instruct-q4_k_m")
    parser.add_argument("--extractive", action="store_true")
    args = parser.parse_args()
    with Path("data/meta/lexical_v3/query_scenarios.csv").open(
        encoding="utf-8-sig"
    ) as source:
        item = next(
            (row for row in csv.DictReader(source) if row["q_id"] == args.q_id), None
        )
    if item is None:
        parser.error("Укажите ID утверждённого случая Gold v2")
    query = Query(item["q3"], item["brand"], item["category"])
    if args.control == "oracle":
        data, answers = _approved_gold()
        gold = next(g for g in _gold(data, answers, draft=False) if g.q_id == args.q_id)
        ref = next(row for row in answers["answers"] if str(row["q_id"]) == args.q_id)
        generator = LlamaCppGenerator(
            args.url,
            args.model,
            schema=CHOICE_SCHEMA if args.extractive else focused_schema(),
            timeout=240,
        )
        args.case_set, args.label, args.prompt = (
            "gold",
            "G7-oracle-extractive" if args.extractive else "G7-oracle-focused",
            "focused-v1",
        )
        args.citation_format, args.strategy = "compact", "C3"
        builder = ContextBuilder.from_export(args.chunks)
        pipeline = RAGPipeline(
            Oracle(gold.groups),
            builder,
            CitedExtractGenerator(generator) if args.extractive else generator,
            prompt_version=args.prompt,
            strategy=args.strategy,
            context_window=1440,
            max_output_tokens=230,
        )
        row = _run(pipeline, args.q_id, query, ref, args)
        row["diagnostic_only"] = True
    else:
        generator = LlamaCppGenerator(args.url, args.model, timeout=210)
        begin = perf_counter()
        row = {
            "config": "G8-no-context",
            "q_id": args.q_id,
            "split": "gold_v2",
            "question": query.text,
            "model": args.model,
            "contexts": [],
            "response": None,
            "technical_error": None,
            "diagnostic_only": True,
        }
        try:
            output = generator.generate(
                'Answer briefly based on general knowledge. Return JSON {"answer":"text"}.',
                query.text,
                max_tokens=100,
            )
        except GeneratorError as error:
            row["technical_error"] = {"type": error.kind, "message": str(error)}
        else:
            row["ungrounded_output"] = asdict(output)
        row["timings_ms"] = {"generation": (perf_counter() - begin) * 1000}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
