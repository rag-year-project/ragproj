"""История, статистика и защищённое удаление записей."""

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query

from yearproj.api.db.session import SessionDependency
from yearproj.api.schemas import (
    DeleteHistoryResponse,
    ErrorResponse,
    HistoryResponse,
    StatsResponse,
    UserResponse,
)
from yearproj.api.services.auth import get_current_user, require_admin
from yearproj.api.services.history import clear_history, list_history, statistics

router = APIRouter(tags=["history"])
_DATABASE_ERROR: dict[int | str, dict[str, Any]] = {
    503: {"model": ErrorResponse, "description": "БД недоступна"}
}
_AUTH_ERRORS: dict[int | str, dict[str, Any]] = {
    401: {"model": ErrorResponse, "description": "Нужен JWT"}
}


@router.get(
    "/history",
    response_model=HistoryResponse,
    summary="История вызовов RAG",
    responses={**_AUTH_ERRORS, **_DATABASE_ERROR},
)
def history(
    session: SessionDependency,
    user: Annotated[UserResponse, Depends(get_current_user)],
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
    brand: Annotated[str | None, Query(max_length=100)] = None,
    status_code: Annotated[int | None, Query(ge=100, le=599)] = None,
) -> HistoryResponse:
    """Новые записи первыми. Доступ по JWT, поскольку история содержит вопросы."""
    return list_history(
        session, limit=limit, offset=offset, brand=brand, status_code=status_code
    )


@router.get(
    "/stats",
    response_model=StatsResponse,
    summary="Сводная статистика RAG",
    responses=_DATABASE_ERROR,
)
def stats(session: SessionDependency) -> StatsResponse:
    """Квантили времени обработки /forward по сохранённым вызовам (nearest rank).

    Ошибки валидации 422 не запускают RAG и не сохраняются. Частичный ответ RAG
    считается успешным HTTP-вызовом. answer_statuses показывает содержательные
    статусы RAG отдельно от HTTP-успеха; это не оценка точности модели.
    """
    return statistics(session)


@router.delete(
    "/history",
    response_model=DeleteHistoryResponse,
    summary="Очистить историю",
    responses={
        **_AUTH_ERRORS,
        **_DATABASE_ERROR,
        403: {"model": ErrorResponse, "description": "Нужны права администратора"},
    },
)
def delete_history(
    session: SessionDependency,
    user: Annotated[UserResponse, Depends(require_admin)],
) -> DeleteHistoryResponse:
    """Удалить все сохранённые записи; статистика также сбрасывается."""
    return DeleteHistoryResponse(deleted=clear_history(session))
