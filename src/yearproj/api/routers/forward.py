"""Выполнение запросов к настоящему RAG-пайплайну."""

from fastapi import APIRouter, HTTPException

from yearproj.api.dependencies import RagDependency
from yearproj.api.schemas import ErrorResponse, ForwardRequest, ForwardResponse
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
        503: {"model": ErrorResponse, "description": "Корпус или модель не готовы"},
        504: {"model": ErrorResponse, "description": "Тайм-аут генерации"},
    },
)
def forward(payload: ForwardRequest, service: RagDependency) -> ForwardResponse:
    """Публичный маршрут. Принимает JSON, возвращает проверенные цитаты и время.

    Частичный ответ или недостаточность доказательств — результат RAG,
    а не техническая ошибка HTTP.
    """
    try:
        return service.answer(payload)
    except (
        RagUnavailable,
        GenerationRunError,
        EvidenceBudgetError,
        PromptBudgetError,
        GeneratorError,
        TimeoutError,
    ) as exc:
        raise _translate_failure(exc) from exc
