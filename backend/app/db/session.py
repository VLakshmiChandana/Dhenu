"""Async SQLAlchemy engine, session factory and FastAPI dependency."""
from __future__ import annotations

import logging
from collections.abc import AsyncGenerator

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from app.core.config import settings

log = logging.getLogger(__name__)


class Base(DeclarativeBase):
    pass


def _build_engine():
    """Create the async engine, adapting the pool to the dialect.

    PostgreSQL is the production target, but the pool options that make
    sense for it (`pool_size`, `max_overflow`) are rejected by the SQLite
    async dialect. Supporting SQLite keeps the whole stack runnable - and
    testable - on a machine with no Postgres server, which is how the
    integration tests and the local demo run.
    """
    dsn = str(settings.postgres_dsn)
    kwargs: dict = {"echo": False}
    if dsn.startswith("sqlite"):
        kwargs["pool_pre_ping"] = False
    else:
        kwargs.update(pool_pre_ping=True, pool_size=10, max_overflow=20,
                      pool_recycle=1800)
    return create_async_engine(dsn, **kwargs)


engine = _build_engine()

SessionLocal = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


async def get_session() -> AsyncGenerator[AsyncSession, None]:
    async with SessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def init_models() -> None:
    """Create tables (dev convenience). Production uses Alembic migrations."""
    # The ORM entities live in `app.models`, not `app.db.models`. The wrong
    # path raised ImportError, which `main.py` swallowed, so the schema was
    # never actually created in dev.
    from app import models  # noqa: F401  (register mappers)

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await conn.run_sync(_add_missing_columns)


def _add_missing_columns(sync_conn) -> None:
    """Repair a dev database that predates a new column.

    `create_all` creates missing *tables* but never alters an existing one,
    so a database created before a column was introduced keeps the old shape
    and every write that uses the new column fails.  On SQLite (the default
    dev database) `ALTER TABLE ... ADD COLUMN` is cheap and safe, so the dev
    database repairs itself on start-up.  Production applies Alembic
    migrations, which remain the authoritative path.
    """
    import sqlalchemy as sa

    inspector = sa.inspect(sync_conn)
    existing_tables = set(inspector.get_table_names())
    dialect = sync_conn.dialect
    for table in Base.metadata.sorted_tables:
        if table.name not in existing_tables:
            continue
        have = {c["name"] for c in inspector.get_columns(table.name)}
        for column in table.columns:
            if column.name in have or column.primary_key:
                continue
            if column.default is None and column.server_default is None:
                continue
            # A NOT NULL column can only be added with a default, otherwise
            # SQLite refuses the statement ("Cannot add a NOT NULL column
            # with default value NULL").
            col = column.copy()
            if col.server_default is None and not col.nullable:
                col.server_default = (
                    sa.false() if isinstance(col.type, sa.Boolean) else sa.text("0")
                )
            try:
                # Build the column definition by hand: `CreateColumn` leaves
                # the server default out, and SQLite refuses a NOT NULL
                # column that has none.
                definition = f"{col.name} {col.type.compile(dialect=dialect)}"
                if col.server_default is not None:
                    if isinstance(col.type, sa.Boolean):
                        definition += " DEFAULT 0"
                    else:
                        arg = col.server_default.arg
                        definition += f" DEFAULT '{arg}'" if isinstance(arg, str) else f" DEFAULT {arg}"
                if not col.nullable:
                    definition += " NOT NULL"
                sync_conn.exec_driver_sql(
                    f"ALTER TABLE {table.name} ADD COLUMN {definition}"
                )
                log.info("added missing column %s.%s", table.name, column.name)
            except Exception as exc:  # pragma: no cover - keep start-up alive
                log.warning(
                    "could not add column %s.%s: %s", table.name, column.name, exc
                )
