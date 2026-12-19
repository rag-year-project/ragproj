"""Выдача JWT и демонстрация проверки токена в Swagger UI."""

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Response
from fastapi.security import OAuth2PasswordRequestForm

from yearproj.api.schemas import ErrorResponse, TokenResponse, UserResponse
from yearproj.api.services.auth import get_current_user, issue_token

router = APIRouter(prefix="/auth", tags=["auth"])

_AUTH_ERRORS: dict[int | str, dict[str, Any]] = {
    401: {"model": ErrorResponse, "description": "Неверные данные или токен"},
    503: {"model": ErrorResponse, "description": "Авторизация не настроена"},
}


@router.post(
    "/token",
    response_model=TokenResponse,
    summary="Получить JWT",
    responses=_AUTH_ERRORS,
)
def login(
    response: Response,
    form: Annotated[OAuth2PasswordRequestForm, Depends()],
) -> TokenResponse:
    """Выдать токен Bearer на 30 минут. Принимает form-urlencoded, не JSON."""
    token = issue_token(form.username, form.password)
    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"
    return token


@router.get(
    "/me",
    response_model=UserResponse,
    summary="Проверить авторизацию",
    responses=_AUTH_ERRORS,
)
def me(user: Annotated[UserResponse, Depends(get_current_user)]) -> UserResponse:
    """Защищённый маршрут. Требуется действительный JWT в Authorization."""
    return user
