"""Описание сервиса без загрузки моделей или корпуса."""

from fastapi import APIRouter

from yearproj.api.schemas import InfoResponse
from yearproj.config import RELEASE

router = APIRouter(tags=["service"])


@router.get("/info", response_model=InfoResponse, summary="Информация о сервисе")
def get_info() -> InfoResponse:
    """Вернуть назначение, версию данных и штатную конфигурацию RAG."""
    return InfoResponse(
        name="Помощник по техническим руководствам",
        description=(
            "Поиск релевантных страниц инструкций к бытовой технике "
            "и генерация ответов с цитатами и ссылками на PDF."
        ),
        corpus_version=RELEASE,
        default_retriever="bm25",
        default_generator="qwen2.5-0.5b-instruct-q4_k_m",
    )
