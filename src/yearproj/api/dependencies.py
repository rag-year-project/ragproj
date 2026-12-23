"""Общий экземпляр RAG-сервиса для маршрутов."""

from typing import Annotated, cast

from fastapi import Depends, Request

from yearproj.api.services.rag import RagService


def get_rag_service(request: Request) -> RagService:
    return cast(RagService, request.app.state.rag_service)


RagDependency = Annotated[RagService, Depends(get_rag_service)]
