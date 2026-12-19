"""Точка входа сервиса FastAPI."""

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from importlib.metadata import version

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from yearproj.api.db.session import database_engine, database_url
from yearproj.api.observability import logger, trace_request
from yearproj.api.routers.auth import router as auth_router
from yearproj.api.routers.forward import router as forward_router
from yearproj.api.routers.history import router as history_router
from yearproj.api.routers.info import router as info_router
from yearproj.api.services.rag import DEFAULT_GENERATOR, DEFAULT_LLAMA_URL, RagService


def create_app(
    rag_service: RagService | None = None, *, db_url: str | None = None
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        engine = database_engine(db_url or database_url())
        application.state.db_engine = engine
        try:
            yield
        finally:
            engine.dispose()

    application = FastAPI(
        title="Помощник по техническим руководствам",
        description=(
            "HTTP-интерфейс RAG по PDF-инструкциям. "
            "Публичные маршруты: /info, /health, /models, /forward. "
            "JWT через /auth/token. История доступна по токену; "
            "удаление — только администратору. /stats показывает статистику."
        ),
        version=version("yearproj"),
        lifespan=lifespan,
        openapi_tags=[
            {"name": "service", "description": "Информация и готовность сервиса"},
            {"name": "rag", "description": "Ответы модели с источниками"},
            {"name": "history", "description": "История и статистика запросов"},
            {"name": "auth", "description": "JWT-авторизация"},
        ],
    )
    application.state.rag_service = rag_service or RagService(
        llama_url=os.environ.get("YEARPROJ_LLAMA_URL", DEFAULT_LLAMA_URL),
        allow_docker_host=os.environ.get("YEARPROJ_ALLOW_DOCKER_LLAMA") == "1",
        generator_model=os.environ.get("YEARPROJ_GENERATOR_MODEL", DEFAULT_GENERATOR),
    )

    application.middleware("http")(trace_request)

    @application.exception_handler(SQLAlchemyError)
    async def database_error(request: Request, exc: SQLAlchemyError) -> JSONResponse:
        # Не раскрываем SQL, параметры запроса, пароль БД и внутренние пути.
        logger.warning(
            "database_failure request_id=%s error_type=%s",
            getattr(request.state, "request_id", "-"),
            type(exc).__name__,
        )
        return JSONResponse(
            status_code=503, content={"detail": "База данных недоступна."}
        )

    application.include_router(history_router)
    application.include_router(info_router)
    application.include_router(forward_router)
    application.include_router(auth_router)
    return application


app = create_app()
