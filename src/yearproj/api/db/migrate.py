"""Программный запуск тех же миграций, что и команда alembic upgrade head."""

from pathlib import Path

from alembic.config import Config

from alembic import command


def migrate(url: str | None = None) -> None:
    root = Path(__file__).resolve().parents[4]
    config = Config(str(root / "alembic.ini"))
    if url is not None:
        config.attributes["database_url"] = url
    command.upgrade(config, "head")
