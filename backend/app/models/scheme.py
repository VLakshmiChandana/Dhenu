from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import DateTime, Float, ForeignKey, String, Text, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.session import Base
from app.db.types import JSONBType


def _uuid() -> str:
    return str(uuid.uuid4())


class Scheme(Base):
    """Government / agri-extension scheme catalogue."""

    __tablename__ = "schemes"
    __table_args__ = (UniqueConstraint("code", name="uq_scheme_code"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    code: Mapped[str] = mapped_column(String(40), index=True)
    name: Mapped[str] = mapped_column(String(200))
    level: Mapped[str] = mapped_column(String(20), index=True)   # central | state | district
    state: Mapped[str | None] = mapped_column(String(80), index=True)
    category: Mapped[str | None] = mapped_column(String(60))
    summary: Mapped[str | None] = mapped_column(Text)
    benefit: Mapped[str | None] = mapped_column(Text)
    eligibility_rules: Mapped[dict | None] = mapped_column(JSONBType)
    apply_url: Mapped[str | None] = mapped_column(String(512))
    doc_source: Mapped[str | None] = mapped_column(String(512))
    last_verified_on: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    is_active: Mapped[bool] = mapped_column(default=True, index=True)


class SchemeMatch(Base):
    __tablename__ = "scheme_matches"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    farmer_id: Mapped[str] = mapped_column(String(36), ForeignKey("farmers.id", ondelete="CASCADE"), index=True)
    scheme_id: Mapped[str] = mapped_column(String(36), ForeignKey("schemes.id", ondelete="CASCADE"))
    score: Mapped[float] = mapped_column(Float, index=True)
    reasons: Mapped[list | None] = mapped_column(JSONBType)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
