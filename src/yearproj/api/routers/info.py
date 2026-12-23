"""Информация о сервисе, модели и состоянии зависимостей."""

from fastapi import APIRouter, HTTPException, Response

from yearproj.api.db.session import SessionDependency, database_ready
from yearproj.api.dependencies import RagDependency
from yearproj.api.schemas import (
    ErrorResponse,
    HealthResponse,
    InfoResponse,
    ModelResponse,
)
from yearproj.config import RELEASE

router = APIRouter(tags=["service"])


@router.get("/info", response_model=InfoResponse, summary="Информация о сервисе")
def get_info(service: RagDependency) -> InfoResponse:
    """Публичный маршрут. Не требует загрузки корпуса или модели."""
    return InfoResponse(
        name="Помощник по техническим руководствам",
        description=(
            "Поиск релевантных страниц инструкций к бытовой технике "
            "и генерация ответов с цитатами и ссылками на PDF."
        ),
        corpus_version=RELEASE,
        default_retriever="bm25",
        default_generator=service.generator_model,
    )


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Готовность RAG-сервиса",
    responses={
        503: {"model": HealthResponse, "description": "Не все компоненты готовы"}
    },
)
def get_health(
    response: Response, service: RagDependency, session: SessionDependency
) -> HealthResponse:
    """200: корпус, генератор и база данных готовы; иначе 503."""
    health = service.health()
    db_ready = database_ready(session)
    ready = health.status == "ready" and db_ready
    if not ready:
        response.status_code = 503
    return HealthResponse(
        status="ready" if ready else "not_ready",
        corpus_ready=health.corpus_ready,
        generator_ready=health.generator_ready,
        database_ready=db_ready,
    )


@router.get("/models", response_model=list[ModelResponse], summary="Модели сервиса")
def list_models(service: RagDependency) -> list[ModelResponse]:
    """Доступная в API конфигурация поиска и генерации."""
    return [service.model()]


@router.get(
    "/models/{model_id}",
    response_model=ModelResponse,
    summary="Конфигурация модели по идентификатору",
    responses={404: {"model": ErrorResponse, "description": "Модель не найдена"}},
)
def get_model(model_id: str, service: RagDependency) -> ModelResponse:
    model = service.model()
    if model_id != model.id:
        raise HTTPException(404, detail="Модель не найдена.")
    return model
