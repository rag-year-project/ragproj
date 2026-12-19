"""Адаптер реального RAGPipeline для HTTP; данные загружаются один раз."""

from http.client import HTTPConnection, HTTPException
from pathlib import Path
from threading import Lock
from typing import cast
from urllib.parse import urlsplit

from yearproj.api.schemas import (
    CitationResponse,
    ClaimResponse,
    ForwardRequest,
    ForwardResponse,
    HealthResponse,
    ModelResponse,
    TimingResponse,
)
from yearproj.config import CORPUS_DIR, RELEASE, prepare
from yearproj.context.context_builder import ContextBuilder
from yearproj.generation.rag_extract import CHOICE_SCHEMA, CitedExtractGenerator
from yearproj.generation.rag_generation import LlamaCppGenerator
from yearproj.generation.rag_prompt import PromptVersion
from yearproj.pipeline.rag_pipeline import (
    Citation,
    FragmentCitation,
    RAGPipeline,
    Retriever,
    fragment_schema,
)
from yearproj.retrieval.rag_retrieval import RetrievalBackend
from yearproj.retrieval.staged_retrieval import Query

DEFAULT_GENERATOR = "qwen2.5-0.5b-instruct-q4_k_m"
DEFAULT_LLAMA_URL = "http://127.0.0.1:18081"
MODEL_ID = "manuals-rag-bm25"
PROMPT_VERSION: PromptVersion = "fragments-minimal-v2"


class RagUnavailable(RuntimeError):
    """Корпус не подготовлен или рабочий индекс не удалось загрузить."""


def _citation(item: Citation) -> CitationResponse:
    return CitationResponse(
        id=item.id,
        document_id=item.source.hit.doc_id,
        page_num=item.source.hit.page_num,
        pdf_url=item.source.pdf_url,
        quote=item.quote,
        pdf_sha256=item.source.pdf_sha256,
        source_span=item.source_span if isinstance(item, FragmentCitation) else None,
        page_span=item.page_span if isinstance(item, FragmentCitation) else None,
    )


class RagService:
    def __init__(
        self,
        *,
        corpus_dir: Path = CORPUS_DIR,
        llama_url: str = DEFAULT_LLAMA_URL,
        generator_model: str = DEFAULT_GENERATOR,
        pipeline: RAGPipeline | None = None,
        allow_docker_host: bool = False,
    ) -> None:
        self.corpus_dir = corpus_dir
        self.llama_url = llama_url
        self.generator_model = generator_model
        self._allow_docker_host = allow_docker_host
        self._generator = LlamaCppGenerator(
            base_url=llama_url,
            model_id=generator_model,
            schema=fragment_schema(id_only=True, minimal=True),
            decoding="tagged",
            allow_docker_host=allow_docker_host,
        )
        self._pipeline = pipeline
        self._load_lock = Lock()
        self._inference_lock = Lock()

    def model(self) -> ModelResponse:
        return ModelResponse(
            id=MODEL_ID,
            retriever="bm25",
            retriever_version="R13",
            generator_model=self.generator_model,
            generator_backend="llama.cpp",
            corpus_version=RELEASE,
            prompt_version=PROMPT_VERSION,
        )

    def _get_pipeline(self) -> RAGPipeline:
        with self._load_lock:
            if self._pipeline is None:
                if not self.corpus_dir.is_dir():
                    raise RagUnavailable(
                        "Корпус не подготовлен. Выполните yearproj --prepare."
                    )
                try:
                    # Проверяем уже установленный архив; HTTP-запрос не скачивает данные.
                    prepare(self.corpus_dir)
                    chunks = self.corpus_dir / "chunks.jsonl"
                    backend = RetrievalBackend.load(
                        "bm25", self.corpus_dir, chunks=chunks
                    )
                    builder = ContextBuilder.from_export(
                        chunks, data=self.corpus_dir.resolve()
                    )
                except (OSError, ValueError, KeyError) as exc:
                    raise RagUnavailable(
                        "Не удалось проверить корпус или построить индекс."
                    ) from exc
                fallback = CitedExtractGenerator(
                    LlamaCppGenerator(
                        base_url=self.llama_url,
                        model_id=self.generator_model,
                        schema=CHOICE_SCHEMA,
                        decoding="static",
                        allow_docker_host=self._allow_docker_host,
                    )
                )
                # Те же штатные параметры, что в CLI: BM25, C3, tagged и recovery.
                self._pipeline = RAGPipeline(
                    cast(Retriever, backend),
                    builder,
                    self._generator,
                    prompt_version=PROMPT_VERSION,
                    citation_format="compact",
                    strategy="C3",
                    context_window=4096,
                    max_output_tokens=512,
                    top_k=10,
                    repair_enabled=True,
                    allow_recovery=True,
                    extractive_fallback=fallback,
                )
            return self._pipeline

    def _generator_ready(self) -> bool:
        address = urlsplit(self.llama_url)
        if address.hostname is None:
            return False
        connection = HTTPConnection(address.hostname, address.port or 80, timeout=2)
        try:
            connection.request("GET", "/health")
            with connection.getresponse() as response:
                return response.status == 200
        except (OSError, HTTPException):
            return False
        finally:
            connection.close()

    def health(self) -> HealthResponse:
        try:
            self._get_pipeline()
        except RagUnavailable:
            corpus_ready = False
        else:
            corpus_ready = True
        generator_ready = self._generator_ready()
        return HealthResponse(
            status="ready" if corpus_ready and generator_ready else "not_ready",
            corpus_ready=corpus_ready,
            generator_ready=generator_ready,
        )

    def answer(self, request: ForwardRequest) -> ForwardResponse:
        pipeline = self._get_pipeline()
        query = Query(
            text=request.question,
            brand=request.brand,
            category=request.category,
            model=request.model,
        )
        # Локальный llama-server обычно работает с одним слотом генерации.
        # Не меняем общие параметры пайплайна из пользовательского запроса.
        with self._inference_lock:
            trace = pipeline.answer(query)
        result = trace.response
        return ForwardResponse(
            answer=result.answer,
            status=result.status,
            claims=[
                ClaimResponse(
                    text=claim.text,
                    citations=[_citation(citation) for citation in claim.citations],
                )
                for claim in result.claims
            ],
            conditional=result.conditional,
            models_in_evidence=list(result.models_in_evidence),
            clarification=result.clarification,
            reason=result.reason,
            visual_check_required=result.visual_check_required,
            retriever=pipeline.retriever.method,
            generator_model=trace.model_id,
            corpus_version=RELEASE,
            answer_mode=trace.answer_mode,
            timings_ms=TimingResponse.model_validate(trace.timings_ms),
            prompt_tokens=trace.prompt_tokens,
            completion_tokens=trace.completion_tokens,
        )
