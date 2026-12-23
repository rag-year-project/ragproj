"""Конфигурация БД и сессия на один HTTP-запрос."""

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, cast

from fastapi import Depends, Request
from sqlalchemy import URL, Engine, create_engine, select
from sqlalchemy.engine import make_url
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from yearproj.api.db.models import Prediction
from yearproj.config import CORPUS_DIR


def database_url() -> str:
    if configured := os.environ.get("YEARPROJ_DATABASE_URL"):
        return configured
    if host := os.environ.get("YEARPROJ_DB_HOST"):
        # URL.create корректно экранирует специальные символы пароля.
        return URL.create(
            "postgresql+psycopg",
            username="yearproj",
            password=os.environ["POSTGRES_PASSWORD"],
            host=host,
            database="yearproj",
        ).render_as_string(hide_password=False)
    # Локальное демо без Docker.
    return URL.create(
        "sqlite", database=str((CORPUS_DIR.parent / "history.sqlite3").resolve())
    ).render_as_string(hide_password=False)


def database_engine(url: str) -> Engine:
    parsed = make_url(url)
    if parsed.get_backend_name() == "sqlite":
        if parsed.database and parsed.database != ":memory:":
            Path(parsed.database).expanduser().parent.mkdir(parents=True, exist_ok=True)
        return create_engine(parsed, connect_args={"check_same_thread": False})
    return create_engine(parsed, pool_pre_ping=True)


def get_session(request: Request) -> Iterator[Session]:
    engine = cast(Engine, request.app.state.db_engine)
    with Session(engine) as session:
        yield session


SessionDependency = Annotated[Session, Depends(get_session)]


def database_ready(session: Session) -> bool:
    """Проверяем не только соединение, но и наличие мигрированной таблицы."""
    try:
        session.execute(select(Prediction.id).limit(1))
    except SQLAlchemyError:
        session.rollback()
        return False
    return True
