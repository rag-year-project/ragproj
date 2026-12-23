"""Ответы по руководствам с указанием физических страниц PDF."""

import argparse
import json
import sys
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import TypedDict

from yearproj.config import CORPUS_DIR, prepare
from yearproj.context.context_builder import ContextBuilder, EvidenceBudgetError
from yearproj.generation.rag_extract import CHOICE_SCHEMA, CitedExtractGenerator
from yearproj.generation.rag_generation import (
    DecodingMode,
    Generation,
    GeneratorError,
    LlamaCppGenerator,
)
from yearproj.generation.rag_prompt import FRAGMENT_PROMPTS, PromptVersion
from yearproj.pipeline.rag_pipeline import (
    RESPONSE_SCHEMA,
    GenerationRunError,
    PromptBudgetError,
    RAGPipeline,
    fragment_schema,
)
from yearproj.rag_cli_output import format_result
from yearproj.retrieval.rag_retrieval import RetrievalBackend
from yearproj.retrieval.staged_retrieval import Query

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


class _ObservedBackend:
    """Записать только сообщения, фактически переданные локальному генератору."""

    def __init__(self, backend: LlamaCppGenerator, prompts: list[dict[str, str]]) -> None:
        self.backend = backend
        self.prompts = prompts
        self.model_id = backend.model_id

    def count_messages(self, system: str, user: str) -> int | None:
        return self.backend.count_messages(system, user)

    def generate(self, system: str, user: str, *, max_tokens: int) -> Generation:
        self.prompts.append({"system": system, "user": user})
        return self.backend.generate(system, user, max_tokens=max_tokens)

    def generate_scoped(
        self, system: str, user: str, *, max_tokens: int, citation_ids: tuple[str, ...]
    ) -> Generation:
        self.prompts.append({"system": system, "user": user})
        return self.backend.generate_scoped(
            system,
            user,
            max_tokens=max_tokens,
            citation_ids=citation_ids,
        )


class _RecoveryOptions(TypedDict, total=False):
    allow_recovery: bool
    extractive_fallback: CitedExtractGenerator


def _diagnostics(row, context, retrieval, outcome, pipeline):
    """Дополнить пользовательский отчёт фактическим контекстом и этапами."""
    if retrieval is not None:
        row["manual_ids"] = retrieval.manual_ids
        row["model_status"] = retrieval.model_status
        row["routing_clarification"] = retrieval.clarification
    if context is not None:
        row["context_tokens"] = context.token_count
        row["context_budget"] = context.token_budget
        row["context_is_estimate"] = context.token_count_is_estimate
        row["context_chunks"] = [
            {"id": identifier, **source.citation(), "text": source.source_text}
            for identifier, source in context.citations().items()
        ]
    if outcome is not None:
        recovery = getattr(outcome, "recovery", None)
        row["recovery"] = asdict(recovery) if recovery is not None else None
        row["shown_contexts"] = getattr(outcome, "shown_contexts", None)
    if row["response"] is not None:
        mode = (
            "extractive"
            if isinstance(pipeline.generator, CitedExtractGenerator)
            else getattr(outcome, "answer_mode", "generative")
        )
        row.update(answer_mode=mode, generation_mode=mode)


def _run(pipeline, query, args):
    started = perf_counter()
    row = {
        "q_id": None,
        "question": query.text,
        "query": asdict(query),
        "split": None,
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
    retrieval = None
    outcome = None
    try:
        trace = pipeline.answer(query)
    except GenerationRunError as exc:
        context = exc.context
        retrieval = exc.retrieval
        outcome = exc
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
        retrieval = trace.retrieval
        outcome = trace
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
    _diagnostics(row, context, retrieval, outcome, pipeline)
    row.setdefault("timings_ms", {"total": (perf_counter() - started) * 1000})
    return row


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


def _questions(args: argparse.Namespace):
    if args.question is not None:
        yield args.question
        return
    while True:
        if sys.stdin.isatty():
            print("Вопрос (Ctrl+D для выхода): ", end="", file=sys.stderr, flush=True)
        try:
            question = input().strip()
        except EOFError:
            return
        if question:
            yield question


def _terminal(
    pipeline: RAGPipeline, args: argparse.Namespace, prompts: list[dict[str, str]]
) -> int:
    """Обработать один ввод или сессию, используя один набор компонентов."""
    report = nullcontext(None)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        report = args.output.open("x", encoding="utf-8")
    exit_status = 0
    with report as stream:
        for question in _questions(args):
            prompts.clear()
            query = Query(question, args.brand, args.category, args.model)
            row = _run(pipeline, query, args)
            if args.verbose or args.json or args.output:
                row["attempt_prompts"] = prompts
            encoded = (
                json.dumps(row, ensure_ascii=False)
                if stream is not None or args.json
                else ""
            )
            if stream is not None:
                stream.write(encoded + "\n")
                stream.flush()
            if args.json:
                print(encoded, flush=True)
            else:
                print(format_result(row, verbose=args.verbose), flush=True)
            if row["technical_error"]:
                exit_status = 2
    return exit_status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument(
        "--prepare",
        action="store_true",
        help="Скачать и проверить подготовленный корпус",
    )
    inputs.add_argument("--question")
    inputs.add_argument(
        "--interactive", action="store_true", help="Читать вопросы до EOF"
    )
    for name in ("brand", "category", "model", "label"):
        parser.add_argument(f"--{name}", default="")
    parser.add_argument(
        "--data", type=Path, help="Свой каталог подготовленного корпуса"
    )
    parser.add_argument(
        "--archive", type=Path, help="Установить проверенный ZIP без сети с --prepare"
    )
    parser.add_argument(
        "--chunks", type=Path, help="Фрагменты JSONL, по умолчанию из корпуса"
    )
    parser.add_argument("--expanded-snapshot", type=Path)
    parser.add_argument("--retriever", choices=("bm25", "tfidf", "e5"), default="bm25")
    parser.add_argument("--e5-index", type=Path)
    parser.add_argument("--e5-model-dir", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:18081")
    parser.add_argument("--generator-model", default="qwen2.5-0.5b-instruct-q4_k_m")
    parser.add_argument("--extractive", action="store_true")
    parser.add_argument(
        "--strict", action="store_true", help="Не восстанавливать частичный ответ"
    )
    parser.add_argument("--decoding", choices=DECODING)
    parser.add_argument("--no-repair", action="store_true")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--context-window", type=int, default=4096)
    parser.add_argument("--max-output-tokens", type=int, default=512)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument(
        "--prompt",
        choices=PROMPTS,
    )
    parser.add_argument(
        "--citation-format", choices=("expanded", "compact"), default="compact"
    )
    parser.add_argument("--strategy", choices=("C1", "C2", "C3", "C4"))
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--verbose", action="store_true", help="Показать этапы, контекст и вывод модели"
    )
    parser.add_argument("--json", action="store_true", help="Печатать отчёт в JSONL")
    args = parser.parse_args(argv)
    if args.archive and not args.prepare:
        parser.error("--archive используется с --prepare")
    if args.prepare and (
        args.data or args.chunks or args.expanded_snapshot or args.output
    ):
        parser.error("--prepare работает только со штатным каталогом кеша")
    if args.question is not None and not args.question.strip():
        parser.error("--question не должен быть пустым")
    args.prompt = args.prompt or (
        "grounded-v1" if args.extractive else "fragments-minimal-v2"
    )
    args.strategy = args.strategy or "C3"
    if args.prompt == "fragments-minimal-v2" and args.decoding is None:
        args.decoding = "tagged"
    if args.extractive and args.decoding in {"scoped", "tagged"}:
        parser.error(
            "Схема выбора извлечённых фрагментов используется с --decoding static"
        )
    if args.extractive and args.prompt in FRAGMENT_PROMPTS:
        parser.error("--extractive несовместим с fragments-copy-v1 и fragments-id-v1")
    if args.data is None:
        try:
            prepare(CORPUS_DIR, args.archive)
        except (OSError, ValueError) as exc:
            parser.error(f"Ошибка подготовки корпуса {CORPUS_DIR}: {exc}")
        args.data = CORPUS_DIR
    if args.prepare:
        print(f"Корпус проверен: {args.data}")
        return 0
    args.chunks = args.chunks or args.data / "chunks.jsonl"
    if not args.chunks.is_file():
        parser.error(f"Не найдены фрагменты: {args.chunks}")
    if args.retriever == "e5" and args.e5_index is None:
        args.e5_index = args.data / "e5.npz"
    backend = RetrievalBackend.load(
        args.retriever,
        args.data,
        expanded_snapshot=args.expanded_snapshot,
        chunks=args.chunks,
        e5_index=args.e5_index,
        e5_model_dir=args.e5_model_dir,
    )
    prompts: list[dict[str, str]] = []

    def generator(
        *, extractive: bool, decoding: DecodingMode | None
    ) -> CitedExtractGenerator | LlamaCppGenerator | _ObservedBackend:
        backend = LlamaCppGenerator(
            base_url=args.url,
            model_id=args.generator_model,
            schema=CHOICE_SCHEMA if extractive else response_schema(args.prompt),
            decoding=decoding,
            timeout=args.timeout,
        )
        if args.verbose or args.json or args.output:
            observed = _ObservedBackend(backend, prompts)
            return CitedExtractGenerator(observed) if extractive else observed
        return CitedExtractGenerator(backend) if extractive else backend

    recovery: _RecoveryOptions = {}
    if not args.strict:
        recovery["allow_recovery"] = True
        if not args.extractive:
            fallback = generator(extractive=True, decoding="static")
            assert isinstance(fallback, CitedExtractGenerator)
            recovery["extractive_fallback"] = fallback
    pipeline = RAGPipeline(
        backend,
        ContextBuilder.from_export(args.chunks, data=args.data.resolve()),
        generator(extractive=args.extractive, decoding=args.decoding),
        prompt_version=args.prompt,
        citation_format=args.citation_format,
        strategy=args.strategy,
        context_window=args.context_window,
        max_output_tokens=args.max_output_tokens,
        top_k=args.top_k,
        repair_enabled=not args.no_repair,
        **recovery,
    )
    try:
        return _terminal(pipeline, args, prompts)
    except FileExistsError:
        parser.error(f"Отчёт уже существует: {args.output}")
    except KeyboardInterrupt:
        print(file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
