"""Postgres-specific column types with graceful fallbacks for SQLite/local tests."""
from __future__ import annotations

from sqlalchemy import JSON
from sqlalchemy.dialects.postgresql import JSONB

try:  # pragma: no cover - depends on pgvector availability
    from pgvector.sqlalchemy import Vector as _Vector

    def Vector(dim: int):  # noqa: N802 - mimics pgvector API
        return _Vector(dim)

    VECTOR_AVAILABLE = True
except Exception:  # pragma: no cover
    VECTOR_AVAILABLE = False

    def Vector(dim: int):  # noqa: N802
        return JSON


JSONBType = JSONB().with_variant(JSON(), "sqlite")
