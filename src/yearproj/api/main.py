"""Точка входа сервиса FastAPI."""

import os
from importlib.metadata import version

from fastapi import FastAPI

from yearproj.api.routers.auth import router as auth_router
from yearproj.api.routers.forward import router as forward_router
from yearproj.api.routers.info import router as info_router
from yearproj.api.services.rag import DEFAULT_GENERATOR, DEFAULT_LLAMA_URL, RagService


def create_app(rag_service: RagService | None = None) -> FastAPI:
    application = FastAPI(
        title="Помощник по техническим руководствам",
        description=(
            "HTTP-интерфейс RAG по PDF-инструкциям. "
            "Публичные маршруты: /info, /health, /models, /forward. "
            "JWT выдаётся через /auth/token; кнопка Authorize позволяет "
            "проверить защищённый /auth/me."
        ),
        version=version("yearproj"),
        openapi_tags=[
            {"name": "service", "description": "Информация и готовность сервиса"},
            {"name": "rag", "description": "Ответы модели с источниками"},
            {"name": "auth", "description": "JWT-авторизация"},
        ],
    )
    application.state.rag_service = rag_service or RagService(
        llama_url=os.environ.get("YEARPROJ_LLAMA_URL", DEFAULT_LLAMA_URL),
        generator_model=os.environ.get("YEARPROJ_GENERATOR_MODEL", DEFAULT_GENERATOR),
    )
    application.include_router(info_router)
    application.include_router(forward_router)
    application.include_router(auth_router)
    return application


app = create_app()
