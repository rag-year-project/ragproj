"""Локальная JWT-авторизация для защищённых маршрутов."""

import os
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from secrets import compare_digest
from typing import Annotated

import jwt
from fastapi import Depends, HTTPException
from fastapi.security import OAuth2PasswordBearer
from pwdlib import PasswordHash
from pwdlib.exceptions import UnknownHashError

from yearproj.api.schemas import TokenResponse, UserResponse

ALGORITHM = "HS256"
ISSUER = "yearproj-api"
AUDIENCE = "yearproj-clients"
TOKEN_MINUTES = 30

oauth2_scheme = OAuth2PasswordBearer(
    tokenUrl="auth/token",
    auto_error=False,
    description="JWT access token. В Swagger нажмите Authorize и войдите.",
)
password_hash = PasswordHash.recommended()


@dataclass(frozen=True)
class AuthSettings:
    username: str
    jwt_secret: str
    password_hash: str
    reader_username: str = ""
    reader_password_hash: str = ""


def _auth_config() -> AuthSettings:
    username = os.environ.get("YEARPROJ_API_USERNAME", "")
    secret = os.environ.get("YEARPROJ_API_JWT_SECRET", "")
    hashed = os.environ.get("YEARPROJ_API_PASSWORD_HASH", "")
    reader = os.environ.get("YEARPROJ_API_READER_USERNAME", "")
    reader_hash = os.environ.get("YEARPROJ_API_READER_PASSWORD_HASH", "")
    if (
        not username
        or len(secret.encode("utf-8")) < 32
        or not hashed
        or bool(reader) != bool(reader_hash)
        or reader == username
    ):
        raise HTTPException(
            503, detail="JWT-авторизация не настроена. Проверьте переменные окружения."
        )
    return AuthSettings(username, secret, hashed, reader, reader_hash)


def _unauthorized() -> HTTPException:
    return HTTPException(
        401,
        detail="Неверные учётные данные или токен.",
        headers={"WWW-Authenticate": "Bearer"},
    )


def _matches(username: str, configured: str) -> bool:
    return bool(configured) and compare_digest(
        username.encode("utf-8"), configured.encode("utf-8")
    )


def issue_token(username: str, password: str) -> TokenResponse:
    settings = _auth_config()
    is_admin = _matches(username, settings.username)
    is_reader = _matches(username, settings.reader_username)
    hashed = settings.reader_password_hash if is_reader else settings.password_hash
    try:
        # Проверяем хеш даже для неверного имени пользователя.
        valid_password = password_hash.verify(password, hashed)
    except (UnknownHashError, ValueError) as exc:
        raise HTTPException(
            503, detail="Настройки JWT-авторизации некорректны."
        ) from exc
    if not (valid_password and (is_admin or is_reader)):
        raise _unauthorized()
    now = datetime.now(UTC)
    token = jwt.encode(
        {
            "sub": username,
            "iat": now,
            "exp": now + timedelta(minutes=TOKEN_MINUTES),
            "iss": ISSUER,
            "aud": AUDIENCE,
        },
        settings.jwt_secret,
        algorithm=ALGORITHM,
    )
    return TokenResponse(access_token=token)


def get_current_user(
    token: Annotated[str | None, Depends(oauth2_scheme)],
) -> UserResponse:
    if token is None:
        raise _unauthorized()
    settings = _auth_config()
    try:
        claims = jwt.decode(
            token,
            settings.jwt_secret,
            algorithms=[ALGORITHM],
            issuer=ISSUER,
            audience=AUDIENCE,
            options={"require": ["sub", "iat", "exp", "iss", "aud"]},
        )
    except jwt.InvalidTokenError as exc:
        raise _unauthorized() from exc
    username = claims["sub"]
    if not isinstance(username, str) or not (
        _matches(username, settings.username)
        or _matches(username, settings.reader_username)
    ):
        raise _unauthorized()
    return UserResponse(username=username)


def require_admin(
    user: Annotated[UserResponse, Depends(get_current_user)],
) -> UserResponse:
    if not _matches(user.username, _auth_config().username):
        raise HTTPException(403, detail="Для операции нужны права администратора.")
    return user
