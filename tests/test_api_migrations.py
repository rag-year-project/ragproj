"""Проверка воспроизводимости миграций: upgrade, check, downgrade, upgrade."""

from pathlib import Path

from alembic.config import Config
from sqlalchemy import inspect

from alembic import command
from yearproj.api.db.session import database_engine


def test_migration_round_trip(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'migration.db'}"
    config = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))
    config.attributes["database_url"] = url
    engine = database_engine(url)
    try:
        command.upgrade(config, "head")
        assert "predictions" in inspect(engine).get_table_names()
        command.check(config)
        command.downgrade(config, "base")
        assert "predictions" not in inspect(engine).get_table_names()
        command.upgrade(config, "head")
        command.check(config)
    finally:
        engine.dispose()
