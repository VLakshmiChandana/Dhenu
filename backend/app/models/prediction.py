from __future__ import annotations

import uuid
from datetime import date, datetime

from sqlalchemy import (
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db.session import Base
from app.db.types import JSONBType


def _uuid() -> str:
    return str(uuid.uuid4())


class DiseaseImage(Base):
    __tablename__ = "disease_images"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    field_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("fields.id", ondelete="SET NULL"), index=True
    )
    farmer_id: Mapped[str | None] = mapped_column(String(36), index=True)
    storage_key: Mapped[str] = mapped_column(String(512))
    sha256: Mapped[str] = mapped_column(String(64), index=True)
    captured_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    lat: Mapped[float | None] = mapped_column(Float)
    lon: Mapped[float | None] = mapped_column(Float)
    device_meta: Mapped[dict | None] = mapped_column(JSONBType)
    label_status: Mapped[str] = mapped_column(String(20), default="unlabeled", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class DiseasePrediction(Base):
    __tablename__ = "disease_predictions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    image_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("disease_images.id", ondelete="CASCADE"), index=True
    )
    field_id: Mapped[str | None] = mapped_column(String(36), index=True)
    model_name: Mapped[str] = mapped_column(String(80))
    model_version: Mapped[str] = mapped_column(String(40))
    label: Mapped[str] = mapped_column(String(120))
    confidence: Mapped[float] = mapped_column(Float)
    topk: Mapped[list | None] = mapped_column(JSONBType)
    severity: Mapped[str | None] = mapped_column(String(40))
    gradcam_key: Mapped[str | None] = mapped_column(String(512))
    is_abstained: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    latency_ms: Mapped[float | None] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class YieldForecast(Base):
    __tablename__ = "yield_forecasts"
    __table_args__ = (UniqueConstraint("field_id", "season", "year", name="uq_field_season_year"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    field_id: Mapped[str] = mapped_column(String(36), ForeignKey("fields.id", ondelete="CASCADE"), index=True)
    crop: Mapped[str] = mapped_column(String(60), index=True)
    season: Mapped[str] = mapped_column(String(16))          # Kharif / Rabi / Zaid
    year: Mapped[int] = mapped_column(Integer, index=True)
    model_name: Mapped[str] = mapped_column(String(80))
    model_version: Mapped[str] = mapped_column(String(40))
    predicted_t_ha: Mapped[float] = mapped_column(Float)
    interval_lo: Mapped[float | None] = mapped_column(Float)
    interval_hi: Mapped[float | None] = mapped_column(Float)
    features_hash: Mapped[str | None] = mapped_column(String(64))
    features: Mapped[dict | None] = mapped_column(JSONBType)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class NdviPoint(Base):
    __tablename__ = "ndvi_points"
    __table_args__ = (UniqueConstraint("field_id", "observed_on", name="uq_field_date"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    field_id: Mapped[str] = mapped_column(String(36), ForeignKey("fields.id", ondelete="CASCADE"), index=True)
    observed_on: Mapped[date] = mapped_column(Date, index=True)
    ndvi: Mapped[float] = mapped_column(Float)
    evi: Mapped[float | None] = mapped_column(Float)
    cloud_pct: Mapped[float | None] = mapped_column(Float)
    source: Mapped[str] = mapped_column(String(40), default="sentinel-2")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ModelRegistry(Base):
    __tablename__ = "model_registry"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String(80), index=True)
    version: Mapped[str] = mapped_column(String(40), index=True)
    stage: Mapped[str] = mapped_column(String(16), default="staging", index=True)  # staging|prod|archived
    artifact_path: Mapped[str] = mapped_column(String(512))
    sha256: Mapped[str | None] = mapped_column(String(64))
    metrics: Mapped[dict | None] = mapped_column(JSONBType)
    trained_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
