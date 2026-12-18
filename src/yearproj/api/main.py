"""Точка входа сервиса FastAPI."""

from importlib.metadata import version

from fastapi import FastAPI

from yearproj.api.routers.info import router as info_router

app = FastAPI(
    title="Помощник по техническим руководствам",
    description="HTTP-интерфейс системы поиска и ответов по PDF-инструкциям.",
    version=version("yearproj"),
)
app.include_router(info_router)
