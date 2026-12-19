"""Изолированная база для API-тестов на настоящей схеме Alembic."""

import os
from collections.abc import Iterator
from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy.engine import make_url
from sqlalchemy.schema import CreateSchema, DropSchema

from yearproj.api.db.migrate import migrate
from yearproj.api.db.session import database_engine


@pytest.fixture(autouse=True)
def api_database(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    if not request.node.path.name.startswith("test_api"):
        yield
        return
    postgres = os.environ.get("YEARPROJ_TEST_POSTGRES_URL")
    if postgres:
        # Каждый тест получает уникальную схему; существующие таблицы не затрагиваем.
        schema = "test_" + uuid4().hex
        engine = database_engine(postgres)
        try:
            with engine.begin() as connection:
                connection.execute(CreateSchema(schema))
            url = (
                make_url(postgres)
                .update_query_dict({"options": f"-csearch_path={schema}"})
                .render_as_string(hide_password=False)
            )
            monkeypatch.setenv("YEARPROJ_DATABASE_URL", url)
            migrate(url)
            yield
        finally:
            with engine.begin() as connection:
                connection.execute(DropSchema(schema, cascade=True, if_exists=True))
            engine.dispose()
    else:
        url = f"sqlite:///{tmp_path / 'history.sqlite3'}"
        monkeypatch.setenv("YEARPROJ_DATABASE_URL", url)
        migrate(url)
        yield
