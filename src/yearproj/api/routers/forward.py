"""Выполнение запросов к настоящему RAG-пайплайну."""

from time import perf_counter

from fastapi import APIRouter, HTTPException, Request

from yearproj.api.db.session import SessionDependency
from yearproj.api.dependencies import RagDependency
from yearproj.api.observability import logger
from yearproj.api.schemas import ErrorResponse, ForwardRequest, ForwardResponse
from yearproj.api.services.history import record_call
from yearproj.api.services.rag import RagUnavailable
from yearproj.context.context_builder import EvidenceBudgetError
from yearproj.generation.rag_generation import GeneratorError
from yearproj.pipeline.rag_pipeline import GenerationRunError, PromptBudgetError

router = APIRouter(tags=["rag"])


def _translate_failure(error: Exception) -> HTTPException:
    if isinstance(error, GenerationRunError):
        error = error.cause
    if isinstance(error, RagUnavailable):
        return HTTPException(503, detail=str(error))
    if isinstance(error, (EvidenceBudgetError, PromptBudgetError)):
        return HTTPException(400, detail="Запрос не помещается в контекст модели.")
    if isinstance(error, TimeoutError) or (
        isinstance(error, GeneratorError) and error.kind == "timeout"
    ):
        return HTTPException(504, detail="Истекло время ожидания модели.")
    if isinstance(error, GeneratorError) and error.kind == "transport":
        return HTTPException(503, detail="Сервер llama.cpp недоступен.")
    return HTTPException(502, detail="Модель не вернула корректный ответ.")


@router.post(
    "/forward",
    summary="Получить ответ по техническому руководству",
    response_model=ForwardResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Превышен бюджет контекста"},
        502: {"model": ErrorResponse, "description": "Некорректный ответ генератора"},
        503: {"model": ErrorResponse, "description": "Корпус, модель или БД не готовы"},
        504: {"model": ErrorResponse, "description": "Тайм-аут генерации"},
    },
)
def forward(
    request: Request,
    payload: ForwardRequest,
    service: RagDependency,
    session: SessionDependency,
) -> ForwardResponse:
    """Публичный маршрут. Принимает JSON, возвращает проверенные цитаты и время.

    Частичный ответ или недостаточность доказательств — результат RAG,
    а не техническая ошибка HTTP.
    """
    started = perf_counter()
    try:
        result = service.answer(payload)
    except (
        RagUnavailable,
        GenerationRunError,
        EvidenceBudgetError,
        PromptBudgetError,
        GeneratorError,
        TimeoutError,
    ) as exc:
        error = _translate_failure(exc)
        root_cause = exc.cause if isinstance(exc, GenerationRunError) else exc
        duration_ms = (perf_counter() - started) * 1000
        logger.warning(
            "rag_failure request_id=%s status_code=%d error_type=%s duration_ms=%.2f",
            request.state.request_id,
            error.status_code,
            type(root_cause).__name__,
            duration_ms,
        )
        record_call(
            session,
            payload,
            duration_ms,
            status_code=error.status_code,
            error_detail=str(error.detail),
        )
        raise error from exc
    duration_ms = (perf_counter() - started) * 1000
    record_call(session, payload, duration_ms, response=result)
    logger.info(
        "rag_result request_id=%s rag_status=%s retriever=%s model=%s corpus=%s "
        "duration_ms=%.2f retrieval_ms=%.2f context_ms=%.2f generation_ms=%.2f validation_ms=%.2f",
        request.state.request_id,
        result.status,
        result.retriever,
        result.generator_model,
        result.corpus_version,
        duration_ms,
        result.timings_ms.retrieval,
        result.timings_ms.context,
        result.timings_ms.generation,
        result.timings_ms.validation,
    )
    return result
