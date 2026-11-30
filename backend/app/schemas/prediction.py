from __future__ import annotations

from datetime import date, datetime
from typing import Any

from pydantic import BaseModel

from app.schemas.common import ORMModel


class DiseasePredictionOut(ORMModel):
    id: str
    image_id: str
    label: str
    confidence: float
    topk: list[dict[str, Any]] = []
    severity: str | None
    is_abstained: bool
    latency_ms: float | None
    model_version: str
    advice: str | None = None
    gradcam_url: str | None = None
    created_at: datetime


class NdviPointOut(ORMModel):
    observed_on: date
    ndvi: float
    evi: float | None
    cloud_pct: float | None
    source: str


class YieldForecastOut(BaseModel):
    id: str
    field_id: str
    crop: str
    season: str
    year: int
    predicted_t_ha: float
    interval_lo: float | None
    interval_hi: float | None
    model_version: str
    feature_contributions: dict[str, float] | None = None


class SchemeMatchOut(BaseModel):
    code: str
    name: str
    eligible: bool
    score: float
    reasons: list[str]
    missing_requirements: list[str]
    apply_url: str | None = None
    benefit: str | None = None
