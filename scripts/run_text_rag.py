"""Рабочий текстовый RAG и сохранение фактических прогонов на открытых вопросах."""

import argparse
import csv
import gzip
import json
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

from rag_run_journal import RunJournal, file_sha256, runtime_identity
from regrade_lexical_pilot import _approved_gold

from yearproj.context_builder import ContextBuilder, EvidenceBudgetError
from yearproj.rag_extract import CHOICE_SCHEMA, CitedExtractGenerator
from yearproj.rag_generation import GeneratorError, LlamaCppGenerator
from yearproj.rag_pipeline import (
    RESPONSE_SCHEMA,
    GenerationRunError,
    PromptBudgetError,
    RAGPipeline,
    fragment_schema,
)
from yearproj.rag_prompt import FRAGMENT_PROMPTS, PromptVersion
from yearproj.rag_retrieval import RetrievalBackend, RetrievalRun
from yearproj.retrieval_contract import RankedHit
from yearproj.staged_retrieval import Query

OPEN_BANK = Path("data/meta/benchmark_pilot_v1/development_validation.jsonl")
GOLD_QUERIES = Path("data/meta/lexical_v3/query_scenarios.csv")
PROMPTS = (
    "grounded-v1",
    "structured-v1",
    "focused-v1",
    "citation-v2",
    "conditional-v3",
    "concise-v1",
    *FRAGMENT_PROMPTS,
)
DECODING = ("free", "json", "static", "scoped", "tagged")


class RecordedRetrieval:
    """Подать те же архивные рабочие ранги во всех сравниваемых конфигурациях."""

    def __init__(self, method: str, path: Path) -> None:
        self.method = method
        self.rows = {}
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["method"] == method:
                    self.rows[row["id"]] = row
        self.case_id = ""

    def search(self, query: Query, top_k: int = 10) -> RetrievalRun:
        row = self.rows[self.case_id]
        if Query(**row["query"]) != query:
            raise ValueError("Вход не совпадает с записанным при ранжировании")
        return RetrievalRun(
            tuple(RankedHit(**hit) for hit in row["hits"][:top_k]),
            tuple(row["manual_ids"]),
            frozenset(row["effective_scope"]),
            row["clarification"],
            row["model_status"],
        )


def _cases(args):
    if args.question:
        yield None, Query(args.question, args.brand, args.category, args.model), None
    elif args.case_set == "gold":
        _, approved = _approved_gold()
        refs = {str(row["q_id"]): row for row in approved["answers"]}
        with GOLD_QUERIES.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                key = row["q_id"]
                yield key, Query(row["q3"], row["brand"], row["category"]), refs[key]
    else:
        with OPEN_BANK.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if args.split is None or row["split"] == args.split:
                    yield row["id"], Query(row["question"]), row


def _run(pipeline, qid, query, reference, args):
    if isinstance(pipeline.retriever, RecordedRetrieval):
        pipeline.retriever.case_id = qid
    row = {
        "q_id": qid,
        "question": query.text,
        "query": asdict(query),
        "split": (reference or {}).get(
            "split", "gold_v2" if args.case_set == "gold" else args.case_set
        ),
        "config": args.label,
        "retriever": pipeline.retriever.method,
        "model": pipeline.generator.model_id,
        "decoding": getattr(args, "decoding", None) or "static",
        "prompt": args.prompt,
        "format": pipeline.evidence_format,
        "repair_enabled": pipeline.repair_enabled,
        "strategy": args.strategy,
        "context_window": pipeline.context_window,
        "max_output_tokens": pipeline.max_output_tokens,
        "top_k": pipeline.top_k,
        "generation_mode": (
            "cited_extract"
            if isinstance(pipeline.generator, CitedExtractGenerator)
            else "abstractive"
        ),
        "contexts": [],
        "response": None,
        "technical_error": None,
    }
    context = None
    try:
        trace = pipeline.answer(query)
    except GenerationRunError as exc:
        context = exc.context
        row.update(
            contexts=[item.source_text for item in exc.context.evidence],
            context_limits=exc.context.limits,
            attempts=exc.attempts,
            finish_reasons=exc.finish_reasons,
            validation_errors=exc.validation_errors,
            timings_ms=exc.timings_ms,
            prompt_tokens=exc.prompt_tokens,
            completion_tokens=exc.completion_tokens,
            hits=[asdict(hit) for hit in exc.retrieval.hits],
            effective_scope=sorted(exc.retrieval.effective_scope),
            technical_error={
                "type": getattr(exc.cause, "kind", type(exc.cause).__name__),
                "message": str(exc.cause),
            },
        )
    except (EvidenceBudgetError, GeneratorError, PromptBudgetError) as exc:
        row["technical_error"] = {
            "type": getattr(exc, "kind", type(exc).__name__),
            "message": str(exc),
        }
    else:
        context = trace.context
        row.update(
            contexts=trace.shown_contexts
            if trace.shown_contexts is not None
            else [item.source_text for item in trace.context.evidence],
            context_limits=trace.context.limits,
            response=asdict(trace.response),
            hits=[asdict(hit) for hit in trace.retrieval.hits],
            effective_scope=sorted(trace.retrieval.effective_scope),
            attempts=trace.attempts,
            finish_reasons=trace.finish_reasons,
            validation_errors=trace.validation_errors,
            timings_ms=trace.timings_ms,
            prompt_tokens=trace.prompt_tokens,
            completion_tokens=trace.completion_tokens,
            budget_unit=trace.budget_unit,
        )
    if context is not None:
        row["context_pages"] = list(
            dict.fromkeys(
                (source.hit.doc_id, source.hit.page_num)
                for evidence in context.evidence
                for source in evidence.sources
            )
        )
        if pipeline.evidence_format == "fragments":
            catalog = context.fragment_citations()
            row["contexts"] = [fragment.text for fragment in catalog.values()]
            row["evidence_fragments"] = [
                {
                    "id": identifier,
                    **fragment.source.citation(),
                    "text": fragment.text,
                    "source_span": [fragment.start, fragment.end],
                    "page_span": fragment.page_span,
                    "pdf_sha256": fragment.source.pdf_sha256,
                }
                for identifier, fragment in catalog.items()
            ]
    # Офлайн-эталон присоединяется после ответа и не входит в Query или промпт.
    if reference:
        row["reference_answer"] = reference["reference_answer"]
        row["expected_outcome"] = reference.get(
            "outcome", reference.get("answerability")
        )
        row["review_status"] = reference.get("human_review", {}).get(
            "status", reference.get("status")
        )
        row["modality"] = reference.get("modality")
    return row


def run_configuration(args, pipeline, *, inputs: dict, **control) -> dict:
    """Идентифицировать входные данные, код и параметры эксперимента."""
    source = Path(__file__).resolve().parent.parent / "src/yearproj"
    modules = (
        "context_builder",
        "rag_extract",
        "rag_generation",
        "rag_pipeline",
        "rag_prompt",
        "rag_retrieval",
        "retrieval_contract",
        "staged_retrieval",
    )
    return {
        "label": args.label,
        "inputs": {name: file_sha256(path) for name, path in inputs.items()},
        "code": {
            **{name: file_sha256(source / f"{name}.py") for name in modules},
            "entrypoint": file_sha256(Path(__file__)),
        },
        "runtime": runtime_identity(args.runtime_manifest, resume=args.resume),
        "model": pipeline.generator.model_id,
        "decoding": args.decoding or "static",
        "extractive": args.extractive,
        "sampling": {"seed": 42, "temperature": 0.0, "timeout": args.timeout},
        "retriever": pipeline.retriever.method,
        "strategy": pipeline.strategy,
        "format": pipeline.evidence_format,
        "prompt": pipeline.prompt_version,
        "repair_enabled": pipeline.repair_enabled,
        "context_window": pipeline.context_window,
        "max_output_tokens": pipeline.max_output_tokens,
        "top_k": pipeline.top_k,
        **control,
    }


def focused_schema() -> dict:
    """Ограниченный объём ответа для диагностического сравнения на малых LLM."""
    schema = deepcopy(RESPONSE_SCHEMA)
    claims = schema["properties"]["claims"]
    claims["maxItems"] = 1
    links = claims["items"]["properties"]["citations"]
    links["maxItems"] = 1
    links["items"]["properties"]["quote"]["maxLength"] = 90
    return schema


def response_schema(prompt: PromptVersion) -> dict:
    if prompt == "fragments-minimal-v2":
        return fragment_schema(id_only=True, minimal=True)
    if prompt in FRAGMENT_PROMPTS:
        return fragment_schema(id_only=prompt == "fragments-id-v1")
    return focused_schema() if prompt == "focused-v1" else RESPONSE_SCHEMA


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--question")
    inputs.add_argument("--case-set", choices=("gold", "open"))
    for name in ("brand", "category", "model", "label"):
        parser.add_argument(f"--{name}", default="")
    parser.add_argument("--split", choices=("development", "validation"))
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--data", type=Path, default=Path("data/jsons"))
    parser.add_argument("--chunks", type=Path, required=True)
    parser.add_argument("--expanded-snapshot", type=Path)
    parser.add_argument("--retriever", choices=("bm25", "tfidf", "e5"), default="bm25")
    parser.add_argument("--rankings", type=Path)
    parser.add_argument("--e5-index", type=Path)
    parser.add_argument("--e5-model-dir", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:18081")
    parser.add_argument("--generator-model", default="qwen2.5-0.5b-instruct-q4_k_m")
    parser.add_argument("--extractive", action="store_true")
    parser.add_argument("--decoding", choices=DECODING)
    parser.add_argument("--runtime-manifest", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-repair", action="store_true")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--context-window", type=int, default=4096)
    parser.add_argument("--max-output-tokens", type=int, default=512)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument(
        "--prompt",
        choices=PROMPTS,
        default="grounded-v1",
    )
    parser.add_argument(
        "--citation-format", choices=("expanded", "compact"), default="compact"
    )
    parser.add_argument("--strategy", choices=("C1", "C2", "C3", "C4"), default="C1")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.rankings and args.case_set != "open":
        parser.error("--rankings используется только с открытым банком")
    if args.case_set and not args.output:
        parser.error("Для оценочного режима требуется --output")
    if args.resume and (
        args.output is None or args.case_set is None or args.runtime_manifest is None
    ):
        parser.error("--resume требует --case-set, --output и --runtime-manifest")
    if args.extractive and args.decoding in {"scoped", "tagged"}:
        parser.error(
            "Схема выбора извлечённых фрагментов используется с --decoding static"
        )
    if args.extractive and args.prompt in FRAGMENT_PROMPTS:
        parser.error("--extractive несовместим с fragments-copy-v1 и fragments-id-v1")
    if args.rankings:
        backend = RecordedRetrieval(args.retriever, args.rankings)
    else:
        backend = RetrievalBackend.load(
            args.retriever,
            args.data,
            expanded_snapshot=args.expanded_snapshot,
            chunks=args.chunks,
            e5_index=args.e5_index,
            e5_model_dir=args.e5_model_dir,
        )
    generator = LlamaCppGenerator(
        base_url=args.url,
        model_id=args.generator_model,
        schema=CHOICE_SCHEMA if args.extractive else response_schema(args.prompt),
        decoding=args.decoding,
        timeout=args.timeout,
    )
    pipeline = RAGPipeline(
        backend,
        ContextBuilder.from_export(args.chunks, data=args.data.resolve()),
        CitedExtractGenerator(generator) if args.extractive else generator,
        prompt_version=args.prompt,
        citation_format=args.citation_format,
        strategy=args.strategy,
        context_window=args.context_window,
        max_output_tokens=args.max_output_tokens,
        top_k=args.top_k,
        repair_enabled=not args.no_repair,
    )
    cases = [
        (q_id, q, ref)
        for q_id, q, ref in _cases(args)
        if not args.ids or q_id in args.ids
    ]
    if not cases or args.ids and {case[0] for case in cases} != set(args.ids):
        parser.error("Один или несколько ID отсутствуют во входной выборке")
    if args.output:
        inputs = {
            "chunks": args.chunks,
            "corpus_pages": args.data / "v2/corpus_pages.jsonl",
            "corpus_manifest": args.data / "v2/corpus_manifest.json",
        }
        if args.case_set:
            inputs["questions"] = OPEN_BANK if args.case_set == "open" else GOLD_QUERIES
        if args.rankings is not None:
            inputs["rankings"] = args.rankings
        elif args.resume:
            parser.error(
                "Для воспроизводимого возобновления рабочего запуска нужны --rankings"
            )
        config = run_configuration(args, pipeline, inputs=inputs, split=args.split)
        with RunJournal(args.output, config, resume=args.resume) as journal:
            for q_id, query, ref in cases:
                if q_id not in journal.rows:
                    journal.append(_run(pipeline, q_id, query, ref, args))
                    print(
                        f"{q_id}: {journal.rows[q_id]['technical_error'] or 'completed'}",
                        flush=True,
                    )
    else:
        q_id, query, ref = cases[0]
        row = _run(pipeline, q_id, query, ref, args)
        print(json.dumps(row, ensure_ascii=False, indent=2))
        if row["technical_error"]:
            raise SystemExit(2)


if __name__ == "__main__":
    main()
