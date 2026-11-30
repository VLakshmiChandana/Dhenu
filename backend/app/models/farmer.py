from __future__ import annotations

import uuid
from datetime import date, datetime

from sqlalchemy import Date, DateTime, Float, ForeignKey, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.session import Base
from app.models.user import User


def _uuid() -> str:
    return str(uuid.uuid4())


class Farmer(Base):
    __tablename__ = "farmers"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="CASCADE"), unique=True, index=True
    )
    full_name: Mapped[str] = mapped_column(String(160))
    phone: Mapped[str] = mapped_column(String(20), index=True)
    village: Mapped[str] = mapped_column(String(120), index=True)
    district: Mapped[str] = mapped_column(String(120), index=True)
    state: Mapped[str] = mapped_column(String(80), index=True)
    pincode: Mapped[str | None] = mapped_column(String(10))
    # PII minimisation: we never store raw Aadhaar; we store a salted HMAC.
    aadhaar_hash: Mapped[str | None] = mapped_column(String(64), index=True)
    land_area_ha: Mapped[float | None] = mapped_column(Float)
    primary_crops: Mapped[str | None] = mapped_column(String(255))
    language: Mapped[str] = mapped_column(String(8), default="en")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    user: Mapped[User] = relationship(back_populates="farmer")
    fields: Mapped[list[Field]] = relationship(  # noqa: F821
        back_populates="farmer", cascade="all, delete-orphan", lazy="selectin"
    )


class Field(Base):
    __tablename__ = "fields"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    farmer_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("farmers.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(120))
    area_ha: Mapped[float] = mapped_column(Float)
    crop: Mapped[str] = mapped_column(String(60), index=True)
    variety: Mapped[str | None] = mapped_column(String(60))
    planting_date: Mapped[date | None] = mapped_column(Date)
    harvest_date: Mapped[date | None] = mapped_column(Date)
    soil_type: Mapped[str | None] = mapped_column(String(60))
    irrigation_type: Mapped[str | None] = mapped_column(String(60))
    # GeoJSON Polygon for the plot boundary (SRID 4326)
    geojson: Mapped[str | None] = mapped_column(Text)
    advisory_email: Mapped[str | None] = mapped_column(String(255))
    advisory_phone: Mapped[str | None] = mapped_column(String(20))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    farmer: Mapped[Farmer] = relationship(back_populates="fields")
    soil_samples: Mapped[list[SoilSample]] = relationship(  # noqa: F821
        back_populates="field", cascade="all, delete-orphan"
    )


class SoilSample(Base):
    __tablename__ = "soil_samples"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    field_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("fields.id", ondelete="CASCADE"), index=True
    )
    ph: Mapped[float | None] = mapped_column(Float)
    ec_ds_m: Mapped[float | None] = mapped_column(Float)          # electrical conductivity
    organic_carbon_pct: Mapped[float | None] = mapped_column(Float)
    n_ppm: Mapped[float | None] = mapped_column(Float)
    p_ppm: Mapped[float | None] = mapped_column(Float)
    k_ppm: Mapped[float | None] = mapped_column(Float)
    s_ppm: Mapped[float | None] = mapped_column(Float)
    zn_ppm: Mapped[float | None] = mapped_column(Float)
    fe_ppm: Mapped[float | None] = mapped_column(Float)
    texture: Mapped[str | None] = mapped_column(String(60))
    sampled_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    source: Mapped[str] = mapped_column(String(40), default="lab")

    field: Mapped[Field] = relationship(back_populates="soil_samples")
