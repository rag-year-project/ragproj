"""Типизированные контракты HTTP-интерфейса."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from yearproj.pipeline.rag_pipeline import Status


class InfoResponse(BaseModel):
    name: str = Field(description="Название сервиса")
    description: str = Field(description="Назначение сервиса")
    corpus_version: str = Field(description="Версия подготовленного корпуса")
    default_retriever: str = Field(description="Метод поиска по умолчанию в RAG")
    default_generator: str = Field(description="Модель генерации по умолчанию в RAG")


class HealthResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    corpus_ready: bool = Field(description="Корпус проверен, индекс загружен")
    generator_ready: bool = Field(description="Сервер llama.cpp ответил на /health")
    database_ready: bool = Field(default=False, description="БД доступна и мигрирована")


class ErrorResponse(BaseModel):
    detail: str


class ModelResponse(BaseModel):
    id: str
    retriever: Literal["bm25"]
    retriever_version: str
    generator_model: str
    generator_backend: Literal["llama.cpp"]
    corpus_version: str
    prompt_version: str


class ForwardRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        json_schema_extra={
            "examples": [
                {
                    "question": "Как заранее отключить автоподогрев?",
                    "brand": "REDMOND",
                    "category": "мультиварка",
                    "model": "RMC-M90",
                }
            ]
        },
    )

    question: str = Field(
        min_length=1, max_length=2000, description="Вопрос пользователя"
    )
    brand: str = Field(default="", max_length=100, description="Бренд устройства")
    category: str = Field(
        default="", max_length=100, description="Категория устройства"
    )
    model: str = Field(default="", max_length=150, description="Модель устройства")


class CitationResponse(BaseModel):
    id: str
    document_id: str
    page_num: int = Field(ge=1, description="Физическая страница PDF (с единицы)")
    pdf_url: str | None
    quote: str
    pdf_sha256: str | None
    source_span: tuple[int, int] | None = None
    page_span: tuple[int, int] | None = None


class ClaimResponse(BaseModel):
    text: str
    citations: list[CitationResponse]


class TimingResponse(BaseModel):
    retrieval: float = Field(ge=0)
    context: float = Field(ge=0)
    generation: float = Field(ge=0)
    validation: float = Field(ge=0)
    total: float = Field(ge=0)


class ForwardResponse(BaseModel):
    answer: str
    status: Status
    claims: list[ClaimResponse]
    conditional: bool
    models_in_evidence: list[str]
    clarification: str | None
    reason: str | None
    visual_check_required: bool
    retriever: str
    generator_model: str
    corpus_version: str
    answer_mode: Literal["generative", "partial_recovery", "extractive"]
    timings_ms: TimingResponse
    prompt_tokens: int | None
    completion_tokens: int | None


class TokenResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"


class UserResponse(BaseModel):
    username: str


class HistoryEntry(BaseModel):
    id: int
    created_at: datetime
    request: ForwardRequest
    status_code: int
    duration_ms: float = Field(ge=0)
    response: ForwardResponse | None
    error_detail: str | None


class HistoryResponse(BaseModel):
    items: list[HistoryEntry]
    total: int = Field(ge=0)
    limit: int
    offset: int


class LatencyQuantiles(BaseModel):
    mean: float | None = Field(description="Средняя задержка, мс")
    p50: float | None = Field(description="50-й перцентиль, мс")
    p95: float | None = Field(description="95-й перцентиль, мс")
    p99: float | None = Field(description="99-й перцентиль, мс")


class AnswerStatusCounts(BaseModel):
    """Содержательные статусы только успешных HTTP-вызовов RAG."""

    answered: int = Field(default=0, ge=0, description="Полный ответ")
    partial: int = Field(default=0, ge=0, description="Частичный ответ")
    needs_clarification: int = Field(default=0, ge=0, description="Нужно уточнение")
    insufficient_evidence: int = Field(
        default=0, ge=0, description="Недостаточно доказательств"
    )
    unclassified: int = Field(
        default=0,
        ge=0,
        description="Успешные вызовы без известного сохранённого статуса RAG",
    )


class StatsResponse(BaseModel):
    total_calls: int = Field(ge=0)
    successful_calls: int = Field(ge=0)
    failed_calls: int = Field(ge=0)
    duration_ms: LatencyQuantiles
    answer_statuses: AnswerStatusCounts


class DeleteHistoryResponse(BaseModel):
    deleted: int = Field(ge=0)
