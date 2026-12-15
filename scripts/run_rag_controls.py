"""Отдельные диагностические прогоны Oracle и генерации без контекста."""

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from evaluate_checkpoint3 import _gold
from regrade_lexical_pilot import _approved_gold

from yearproj.cli import (
    DECODING,
    GOLD_QUERIES,
    PROMPTS,
    _run,
    response_schema,
    run_configuration,
)
from yearproj.context.context_builder import ContextBuilder
from yearproj.generation.rag_extract import CHOICE_SCHEMA, CitedExtractGenerator
from yearproj.generation.rag_generation import GeneratorError, LlamaCppGenerator
from yearproj.generation.rag_prompt import FRAGMENT_PROMPTS
from yearproj.pipeline.rag_pipeline import RAGPipeline
from yearproj.rag_run_journal import RunJournal, configuration_key
from yearproj.retrieval.rag_retrieval import RetrievalRun
from yearproj.retrieval.retrieval_contract import RankedHit
from yearproj.retrieval.staged_retrieval import Query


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


def _oracle(args, questions, ids):
    data, answers = _approved_gold()
    gold = {record.q_id: record for record in _gold(data, answers, draft=False)}
    references = {str(row["q_id"]): row for row in answers["answers"]}
    generator = LlamaCppGenerator(
        args.url,
        args.model,
        schema=CHOICE_SCHEMA if args.extractive else response_schema(args.prompt),
        decoding=args.decoding,
        timeout=args.timeout,
    )
    args.case_set = "gold"
    args.label = args.label or (
        "G7-oracle-extractive" if args.extractive else "G7-oracle-focused"
    )
    builder = ContextBuilder.from_export(args.chunks, data=args.data.resolve())
    inputs = {
        "chunks": args.chunks,
        "corpus_pages": args.data / "v2/corpus_pages.jsonl",
        "corpus_manifest": args.data / "v2/corpus_manifest.json",
        "questions": GOLD_QUERIES,
        "control_code": Path(__file__),
    }
    if args.control == "evidence-oracle":
        from yearproj.evaluation import evidence_oracle

        cases = evidence_oracle.load_evidence_oracles(
            args.evidence_catalog, builder, pdf_root=args.pdf_root
        )
        missing = set(ids) - cases.keys()
        if missing:
            raise ValueError(
                f"Evidence Oracle: нет проверенного контекста для {sorted(missing)}"
            )
        inputs["evidence_catalog"] = args.evidence_catalog
        inputs["evidence_oracle_code"] = Path(evidence_oracle.__file__)
    else:
        cases = {key: Oracle(gold[key].groups) for key in ids}
    pipeline = RAGPipeline(
        cases[ids[0]],
        getattr(cases[ids[0]], "builder", builder),
        CitedExtractGenerator(generator) if args.extractive else generator,
        prompt_version=args.prompt,
        citation_format=args.citation_format,
        strategy=args.strategy,
        context_window=args.context_window,
        max_output_tokens=args.max_output_tokens,
        repair_enabled=not args.no_repair,
    )
    config = run_configuration(
        args,
        pipeline,
        inputs=inputs,
        oracle_mode=args.control,
        case_ids=sorted(ids),
        oracle_reference_sha256=configuration_key(answers),
        oracle_pages={
            key: [[hit.doc_id, hit.page_num] for hit in item.hits]
            for key, item in cases.items()
            if key in ids
        },
    )
    with RunJournal(args.output, config, resume=args.resume) as journal:
        for q_id in ids:
            if q_id not in journal.rows:
                case = cases[q_id]
                pipeline.retriever = case
                pipeline.builder = getattr(case, "builder", builder)
                row = _run(pipeline, q_id, questions[q_id], references[q_id], args)
                journal.append(
                    {
                        **row,
                        "diagnostic_only": True,
                        "oracle_mode": args.control,
                        "oracle_limitations": getattr(case, "limitations", ()),
                        "oracle_textual_scope": getattr(case, "textual_scope", None),
                    }
                )
                print(f"{q_id}: {row['technical_error'] or 'completed'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", choices=("oracle", "evidence-oracle", "no-context"))
    case = parser.add_mutually_exclusive_group(required=True)
    case.add_argument("--q-id")
    case.add_argument("--ids", nargs="+")
    parser.add_argument("--chunks", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/jsons"))
    parser.add_argument("--evidence-catalog", type=Path)
    parser.add_argument("--pdf-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--url", default="http://127.0.0.1:18082")
    parser.add_argument("--model", default="qwen2.5-1.5b-instruct-q4_k_m")
    parser.add_argument("--extractive", action="store_true")
    parser.add_argument("--decoding", choices=DECODING)
    parser.add_argument("--prompt", choices=PROMPTS, default="focused-v1")
    parser.add_argument("--strategy", choices=("C1", "C2", "C3", "C4"), default="C3")
    parser.add_argument(
        "--citation-format", choices=("expanded", "compact"), default="compact"
    )
    parser.add_argument("--label")
    parser.add_argument("--context-window", type=int, default=1440)
    parser.add_argument("--max-output-tokens", type=int, default=230)
    parser.add_argument("--timeout", type=float, default=240)
    parser.add_argument("--runtime-manifest", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-repair", action="store_true")
    args = parser.parse_args()
    ids = args.ids or [args.q_id]
    if len(set(ids)) != len(ids):
        parser.error("Каждый ID в диагностике должен встречаться один раз")
    if args.resume and (not args.runtime_manifest or args.control == "no-context"):
        parser.error("--resume требует Oracle и --runtime-manifest")
    if args.control == "evidence-oracle" and not args.evidence_catalog:
        parser.error("Evidence Oracle требует --evidence-catalog")
    if args.control != "evidence-oracle" and (args.evidence_catalog or args.pdf_root):
        parser.error(
            "--evidence-catalog и --pdf-root используются только с Evidence Oracle"
        )
    if args.extractive and args.decoding in {"scoped", "tagged"}:
        parser.error("Для извлечения используется отдельная схема выбора фрагментов")
    if args.extractive and args.prompt in FRAGMENT_PROMPTS:
        parser.error("--extractive несовместим с fragments-copy-v1 и fragments-id-v1")
    with GOLD_QUERIES.open(encoding="utf-8-sig", newline="") as source:
        questions = {
            row["q_id"]: Query(row["q3"], row["brand"], row["category"])
            for row in csv.DictReader(source)
        }
    if not set(ids).issubset(questions):
        parser.error("Укажите ID утверждённых случаев Gold v2")
    if args.control != "no-context":
        _oracle(args, questions, ids)
        return
    if len(ids) != 1:
        parser.error("Для no-context укажите один --q-id")
    query = questions[ids[0]]
    generator = LlamaCppGenerator(args.url, args.model, timeout=210)
    begin = perf_counter()
    row = {
        "config": "G8-no-context",
        "q_id": ids[0],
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
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
