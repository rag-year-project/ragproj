"""Типизированные контракты HTTP-интерфейса."""

from pydantic import BaseModel, Field


class InfoResponse(BaseModel):
    name: str = Field(description="Название сервиса")
    description: str = Field(description="Назначение сервиса")
    corpus_version: str = Field(description="Версия подготовленного корпуса")
    default_retriever: str = Field(description="Метод поиска по умолчанию в RAG")
    default_generator: str = Field(description="Модель генерации по умолчанию в RAG")
