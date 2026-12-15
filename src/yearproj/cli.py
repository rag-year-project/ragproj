"""Рабочий текстовый RAG и сохранение фактических прогонов на открытых вопросах."""

import argparse
import csv
import gzip
import json
import sys
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from yearproj.config import CORPUS_DIR, LEXICAL_CONFIG, MVP_DATA, PROJECT_ROOT
from yearproj.context.context_builder import ContextBuilder, EvidenceBudgetError
from yearproj.generation.rag_extract import CHOICE_SCHEMA, CitedExtractGenerator
from yearproj.generation.rag_generation import GeneratorError, LlamaCppGenerator
from yearproj.generation.rag_prompt import FRAGMENT_PROMPTS, PromptVersion
from yearproj.pipeline.rag_pipeline import (
    RESPONSE_SCHEMA,
    GenerationRunError,
    PromptBudgetError,
    RAGPipeline,
    fragment_schema,
)
from yearproj.rag_cli_output import format_result
from yearproj.rag_run_journal import RunJournal, file_sha256, runtime_identity
from yearproj.retrieval.rag_retrieval import RetrievalBackend, RetrievalRun
from yearproj.retrieval.retrieval_contract import RankedHit
from yearproj.retrieval.staged_retrieval import Query

OPEN_BANK = PROJECT_ROOT / "data/meta/benchmark_pilot_v1/development_validation.jsonl"
GOLD_QUERIES = PROJECT_ROOT / "data/meta/lexical_v3/query_scenarios.csv"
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

    def __init__(self, backend, prompts: list[dict[str, str]]):
        self.backend = backend
        self.prompts = prompts
        self.model_id = backend.model_id

    def count_messages(self, system, user):
        return self.backend.count_messages(system, user)

    def generate(self, system, user, *, max_tokens):
        self.prompts.append({"system": system, "user": user})
        return self.backend.generate(system, user, max_tokens=max_tokens)

    def generate_scoped(self, system, user, *, max_tokens, citation_ids):
        self.prompts.append({"system": system, "user": user})
        return self.backend.generate_scoped(
            system,
            user,
            max_tokens=max_tokens,
            citation_ids=citation_ids,
        )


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
    if args.case_set == "gold":
        from yearproj.evaluation.gold import load_approved_gold

        _, approved = load_approved_gold()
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


def _run(pipeline, qid, query, reference, args):
    started = perf_counter()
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
    if getattr(args, "user_mode", False):
        _diagnostics(row, context, retrieval, outcome, pipeline)
        row.setdefault("timings_ms", {"total": (perf_counter() - started) * 1000})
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
    source = Path(__file__).resolve().parent
    modules = (
        "context/context_builder",
        "generation/rag_extract",
        "generation/rag_generation",
        "generation/rag_prompt",
        "generation/rag_recovery",
        "pipeline/rag_pipeline",
        "retrieval/rag_retrieval",
        "retrieval/retrieval_contract",
        "retrieval/staged_retrieval",
    )
    return {
        "label": args.label,
        "inputs": {name: file_sha256(path) for name, path in inputs.items()},
        "code": {
            **{name: file_sha256(source / f"{name}.py") for name in modules},
            "entrypoint": file_sha256(Path(__file__)),
            "lexical_config": file_sha256(LEXICAL_CONFIG),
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
            row = _run(pipeline, None, query, None, args)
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
        help="Подготовить чанки и снимок E7 для локального запуска",
    )
    inputs.add_argument("--question")
    inputs.add_argument(
        "--interactive", action="store_true", help="Читать вопросы до EOF"
    )
    inputs.add_argument("--case-set", choices=("gold", "open"))
    for name in ("brand", "category", "model", "label"):
        parser.add_argument(f"--{name}", default="")
    parser.add_argument("--split", choices=("development", "validation"))
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--data", type=Path, default=CORPUS_DIR)
    parser.add_argument(
        "--chunks", type=Path, help="Для CLI по умолчанию .tmp/rag-mvp/chunks.jsonl"
    )
    parser.add_argument("--expanded-snapshot", type=Path)
    parser.add_argument("--retriever", choices=("bm25", "tfidf", "e5"), default="bm25")
    parser.add_argument("--rankings", type=Path)
    parser.add_argument("--e5-index", type=Path)
    parser.add_argument("--e5-model-dir", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:18081")
    parser.add_argument("--generator-model", default="qwen2.5-0.5b-instruct-q4_k_m")
    parser.add_argument("--extractive", action="store_true")
    parser.add_argument(
        "--strict", action="store_true", help="Не восстанавливать частичный ответ"
    )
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
    if args.prepare:
        from yearproj.corpus_rag import export_chunks
        from yearproj.corpus_release_audit import materialize

        if (
            args.data != CORPUS_DIR
            or args.chunks
            or args.expanded_snapshot
            or args.output
        ):
            parser.error("--prepare работает со штатным корпусом и путями .tmp/rag-mvp")
        count = export_chunks(MVP_DATA / "chunks.jsonl")
        materialize(CORPUS_DIR, "v2_3", MVP_DATA / "e7")
        print(f"Готово: {count} фрагментов и снимок E7 в {MVP_DATA}")
        return 0
    args.user_mode = args.case_set is None
    if args.user_mode:
        if args.question is not None and not args.question.strip():
            parser.error("--question не должен быть пустым")
        if args.ids or args.split or args.rankings or args.resume:
            parser.error("--ids, --split, --rankings и --resume относятся к --case-set")
        args.chunks = args.chunks or MVP_DATA / "chunks.jsonl"
        if not args.chunks.is_file():
            parser.error(
                f"Не найдена выгрузка чанков {args.chunks}. Выполните yearproj --prepare или укажите --chunks."
            )
        if args.expanded_snapshot is None and (MVP_DATA / "e7").is_dir():
            args.expanded_snapshot = MVP_DATA / "e7"
    elif args.verbose or args.json or args.strict:
        parser.error("--verbose, --json и --strict относятся к терминальному режиму")
    if args.chunks is None:
        parser.error("Для оценочного режима требуется --chunks")
    args.prompt = args.prompt or (
        "fragments-minimal-v2"
        if args.user_mode and not args.extractive
        else "grounded-v1"
    )
    args.strategy = args.strategy or ("C3" if args.user_mode else "C1")
    if (
        args.user_mode
        and args.prompt == "fragments-minimal-v2"
        and args.decoding is None
    ):
        args.decoding = "tagged"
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
    prompts = []

    def generator(*, extractive: bool, decoding: str | None):
        backend = LlamaCppGenerator(
            base_url=args.url,
            model_id=args.generator_model,
            schema=CHOICE_SCHEMA if extractive else response_schema(args.prompt),
            decoding=decoding,
            timeout=args.timeout,
        )
        if args.user_mode and (args.verbose or args.json or args.output):
            backend = _ObservedBackend(backend, prompts)
        return CitedExtractGenerator(backend) if extractive else backend

    recovery = {}
    if args.user_mode and not args.strict:
        recovery["allow_recovery"] = True
        if not args.extractive:
            recovery["extractive_fallback"] = generator(
                extractive=True, decoding="static"
            )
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
    if args.user_mode:
        try:
            return _terminal(pipeline, args, prompts)
        except FileExistsError:
            parser.error(f"Отчёт уже существует: {args.output}")
        except KeyboardInterrupt:
            print(file=sys.stderr)
            return 130
    cases = [
        (q_id, q, ref)
        for q_id, q, ref in _cases(args)
        if not args.ids or q_id in args.ids
    ]
    if not cases or args.ids and {case[0] for case in cases} != set(args.ids):
        parser.error("Один или несколько ID отсутствуют во входной выборке")
    inputs = {
        "chunks": args.chunks,
        "corpus_pages": args.data / "v2/corpus_pages.jsonl",
        "corpus_manifest": args.data / "v2/corpus_manifest.json",
        "questions": OPEN_BANK if args.case_set == "open" else GOLD_QUERIES,
    }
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


if __name__ == "__main__":
    raise SystemExit(main())
