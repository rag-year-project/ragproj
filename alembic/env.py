"""Alembic использует тот же URL БД, что и приложение."""

from alembic import context
from yearproj.api.db.models import Base
from yearproj.api.db.session import database_engine, database_url

config = context.config
target_metadata = Base.metadata
url = config.attributes.get("database_url") or database_url()

if context.is_offline_mode():
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()
else:
    engine = database_engine(url)
    try:
        with engine.connect() as connection:
            context.configure(connection=connection, target_metadata=target_metadata)
            with context.begin_transaction():
                context.run_migrations()
    finally:
        engine.dispose()
