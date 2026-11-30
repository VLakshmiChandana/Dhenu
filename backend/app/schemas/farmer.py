from __future__ import annotations

from datetime import date, datetime

from pydantic import BaseModel, Field

from app.schemas.common import ORMModel


class FieldCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    area_ha: float = Field(gt=0, le=10000)
    crop: str = Field(min_length=2, max_length=60)
    variety: str | None = None
    planting_date: date | None = None
    harvest_date: date | None = None
    soil_type: str | None = None
    irrigation_type: str | None = None
    geojson: str | None = None
    center_lat: float | None = None
    center_lon: float | None = None


class FieldOut(ORMModel):
    id: str
    name: str
    area_ha: float
    crop: str
    variety: str | None
    planting_date: date | None
    harvest_date: date | None
    soil_type: str | None
    irrigation_type: str | None
    geojson: str | None


class SoilSampleIn(BaseModel):
    ph: float | None = Field(default=None, ge=0, le=14)
    ec_ds_m: float | None = None
    organic_carbon_pct: float | None = None
    n_ppm: float | None = None
    p_ppm: float | None = None
    k_ppm: float | None = None
    s_ppm: float | None = None
    zn_ppm: float | None = None
    fe_ppm: float | None = None
    texture: str | None = None
    source: str = "lab"


class SoilSampleOut(ORMModel):
    id: str
    field_id: str
    ph: float | None
    ec_ds_m: float | None
    organic_carbon_pct: float | None
    n_ppm: float | None
    p_ppm: float | None
    k_ppm: float | None
    s_ppm: float | None
    sampled_at: datetime
