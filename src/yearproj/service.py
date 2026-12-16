"""Синхронный сервис ответов и общая с CLI сборка RAG."""

import os
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from yearproj.config import corpus_dir, prepare
from yearproj.context.context_builder import ContextBuilder, ContextStrategy
from yearproj.generation.rag_extract import CHOICE_SCHEMA, CitedExtractGenerator
from yearproj.generation.rag_generation import (
    DecodingMode,
    Generator,
    GeneratorError,
    LlamaCppGenerator,
)
from yearproj.generation.rag_prompt import FRAGMENT_PROMPTS, PromptVersion
from yearproj.pipeline.rag_pipeline import (
    RESPONSE_SCHEMA,
    GenerationRunError,
    RAGPipeline,
    RAGResponse,
    fragment_schema,
)
from yearproj.retrieval.rag_retrieval import Method, RetrievalBackend
from yearproj.retrieval.staged_retrieval import Query

DEFAULT_URL = "http://127.0.0.1:18081"
DEFAULT_MODEL = "qwen2.5-0.5b-instruct-q4_k_m"
DEFAULT_PROMPT = "fragments-minimal-v2"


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


def build_pipeline(
    *,
    data: Path,
    chunks: Path,
    retriever: Method = "bm25",
    expanded_snapshot: Path | None = None,
    e5_index: Path | None = None,
    e5_model_dir: Path | None = None,
    url: str,
    model: str,
    timeout: float,
    prompt: PromptVersion = DEFAULT_PROMPT,
    decoding: DecodingMode | None = "tagged",
    extractive: bool = False,
    allow_recovery: bool = True,
    propagate_backend_errors: bool = False,
    citation_format: Literal["expanded", "compact"] = "compact",
    strategy: ContextStrategy = "C3",
    context_window: int = 4096,
    max_output_tokens: int = 512,
    top_k: int = 10,
    repair_enabled: bool = True,
    wrap_generator: Callable[[LlamaCppGenerator], Generator] | None = None,
) -> RAGPipeline:
    """Собрать компоненты один раз для всех вопросов сессии."""
    if retriever == "e5" and e5_index is None:
        e5_index = data / "e5.npz"

    def generator(schema: dict, mode: DecodingMode | None) -> Generator:
        client = LlamaCppGenerator(
            base_url=url,
            model_id=model,
            schema=schema,
            decoding=mode,
            timeout=timeout,
        )
        return wrap_generator(client) if wrap_generator else client

    fallback = None
    if extractive:
        primary = CitedExtractGenerator(generator(CHOICE_SCHEMA, decoding))
    else:
        primary = generator(response_schema(prompt), decoding)
        if allow_recovery:
            fallback = CitedExtractGenerator(generator(CHOICE_SCHEMA, "static"))
    backend = RetrievalBackend.load(
        retriever,
        data,
        expanded_snapshot=expanded_snapshot,
        chunks=chunks,
        e5_index=e5_index,
        e5_model_dir=e5_model_dir,
    )
    return RAGPipeline(
        backend,
        ContextBuilder.from_export(chunks, data=data.resolve()),
        primary,
        prompt_version=prompt,
        citation_format=citation_format,
        strategy=strategy,
        context_window=context_window,
        max_output_tokens=max_output_tokens,
        top_k=top_k,
        repair_enabled=repair_enabled,
        allow_recovery=allow_recovery,
        extractive_fallback=fallback,
        propagate_backend_errors=propagate_backend_errors,
    )


def _public_response(response: RAGResponse) -> dict:
    sources = []
    if response.status in {"answered", "partial"}:
        for claim in response.claims:
            for citation in claim.citations:
                source = citation.source
                item = {
                    "doc_id": source.hit.doc_id,
                    "page": source.hit.page_num,
                    "quote": citation.quote,
                    "url": source.pdf_url or None,
                }
                if item not in sources:
                    sources.append(item)
        if not sources:
            raise ValueError("Ответ без подтверждённых источников")

    return {
        "status": response.status,
        "answer": "" if response.status == "needs_clarification" else response.answer,
        "clarification": response.clarification,
        "visual_check_required": response.visual_check_required,
        "sources": sources,
    }


@dataclass
class RAGService:
    pipeline: RAGPipeline

    def ask(self, query: Query) -> dict:
        """Обработать независимый вопрос без сохранения истории и трассировки."""
        try:
            trace = self.pipeline.answer(query)
        except (GenerationRunError, GeneratorError) as exc:
            # При подсчёте токенов нет обёртки GenerationRunError.
            cause = exc.cause if isinstance(exc, GenerationRunError) else exc
            if isinstance(cause, TimeoutError) or (
                isinstance(cause, GeneratorError)
                and (cause.kind == "timeout" or cause.http_status in {408, 504})
            ):
                raise TimeoutError("Истекло время запроса к llama.cpp") from exc
            if isinstance(cause, ConnectionError) or (
                isinstance(cause, GeneratorError)
                and (cause.kind == "transport" or cause.http_status in {502, 503})
            ):
                raise ConnectionError("Сервер llama.cpp недоступен") from exc
            raise
        return _public_response(trace.response)


def build_service() -> RAGService:
    """Подготовить корпус и живой клиент llama.cpp при запуске приложения."""
    data = corpus_dir()
    prepare(data)
    return RAGService(
        build_pipeline(
            data=data,
            chunks=data / "chunks.jsonl",
            url=os.getenv("LLAMA_URL", DEFAULT_URL),
            model=os.getenv("LLAMA_MODEL", DEFAULT_MODEL),
            timeout=float(os.getenv("RAG_TIMEOUT_SECONDS", "180")),
            propagate_backend_errors=True,
        )
    )
