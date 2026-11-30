from __future__ import annotations

import json
import logging
from datetime import date

from fastapi import APIRouter, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.api.deps import CurrentUser, SessionDep
from app.ml.features import aggregate_weather, build_feature_vector, ndvi_features
from app.ml.inference.yield_model import forecaster
from app.models.farmer import Field, SoilSample
from app.models.prediction import NdviPoint, YieldForecast
from app.schemas.prediction import YieldForecastOut
from app.services.weather import weather_client

log = logging.getLogger(__name__)

router = APIRouter(prefix="/yield", tags=["yield"])

SEASON_MONTHS = {"kharif": (6, 9), "rabi": (11, 2), "zaid": (3, 5)}

# The training corpus uses the official USDA/FAO season vocabulary. "Zaid" is
# the Indian name for the summer season, so it is mapped onto "Summer" - the
# one-hot would otherwise be all-zeros and the model would lose the season.
SEASON_CANONICAL = {"zaid": "summer", "kharif": "kharif", "rabi": "rabi"}


def _season_for(month: int) -> str:
    if 6 <= month <= 10:
        return "kharif"
    if month >= 11 or month <= 2:
        return "rabi"
    return "zaid"


def _field_centroid(field: Field) -> tuple[float, float]:
    """Centroid of the plot geometry, falling back to the Bengaluru default.

    Latitude/longitude are model features (they carry the agro-climatic
    gradient), so a hard-coded coordinate for every field would systematically
    mislead the forecaster.

    The stored geometry is not always a Polygon - a single-point plot is
    stored as a GeoJSON Point, whose ``coordinates`` are ``[lon, lat]``
    rather than a list of rings.
    """
    if field.geojson:
        try:
            geom = json.loads(field.geojson)
            gtype = geom.get("type")
            if gtype == "Point":
                lon, lat = geom["coordinates"][0], geom["coordinates"][1]
                return float(lat), float(lon)
            if gtype == "Polygon":
                ring = geom["coordinates"][0]
                lon = sum(p[0] for p in ring) / len(ring)
                lat = sum(p[1] for p in ring) / len(ring)
                return float(lat), float(lon)
            if gtype == "Feature":
                return _geojson_centroid(geom.get("geometry") or {})
        except Exception:
            log.warning("field %s has unreadable geojson; using default centroid", field.id)
    return 12.97, 77.59


def _geojson_centroid(geom: dict) -> tuple[float, float]:
    """Centroid of a bare GeoJSON geometry object."""
    gtype = geom.get("type")
    coords = geom.get("coordinates")
    if gtype == "Point" and coords and len(coords) >= 2:
        return float(coords[1]), float(coords[0])
    if gtype == "Polygon" and coords:
        ring = coords[0]
        return (
            float(sum(p[1] for p in ring) / len(ring)),
            float(sum(p[0] for p in ring) / len(ring)),
        )
    raise ValueError(f"unsupported geometry: {gtype}")


@router.post("/forecast", response_model=YieldForecastOut)
async def forecast(
    session: SessionDep,
    user: CurrentUser,
    field_id: str = Query(...),
    season: str | None = Query(default=None),
    year: int | None = Query(default=None),
) -> YieldForecastOut:
    # `selectinload` is required: touching `field.farmer.user_id` on a lazy
    # relationship triggers a synchronous IO call from inside the async
    # event loop, which SQLAlchemy rejects with MissingGreenlet.
    field = await session.scalar(
        select(Field).where(Field.id == field_id).options(selectinload(Field.farmer))
    )
    if field is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Field not found")
    if field.farmer.user_id != user.id:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Not your field")

    today = date.today()
    season = season or _season_for(today.month)
    year = year or today.year
    s_month, e_month = SEASON_MONTHS.get(season, (6, 9))
    if s_month > e_month:
        start = date(year - 1, s_month, 1)
        end = date(year, e_month, 28)
    else:
        start = date(year, s_month, 1)
        end = date(year, e_month, 28)

    lat, lon = _field_centroid(field)
    daily = await weather_client.daily(lat, lon, start, min(end, today))
    weather = aggregate_weather(daily)

    ndvi_rows = await session.scalars(
        select(NdviPoint).where(NdviPoint.field_id == field_id).order_by(NdviPoint.observed_on)
    )
    ndvi = ndvi_features([(r.observed_on, r.ndvi) for r in ndvi_rows])

    soil_row = await session.scalar(
        select(SoilSample).where(SoilSample.field_id == field_id).order_by(SoilSample.sampled_at.desc())
    )
    soil = {}
    if soil_row:
        soil = {
            "ph": soil_row.ph, "ec_ds_m": soil_row.ec_ds_m,
            "organic_carbon_pct": soil_row.organic_carbon_pct, "n_ppm": soil_row.n_ppm,
            "p_ppm": soil_row.p_ppm, "k_ppm": soil_row.k_ppm, "s_ppm": soil_row.s_ppm,
        }

    feats = build_feature_vector(
        weather=weather, ndvi=ndvi, soil=soil, crop=field.crop,
        area_ha=field.area_ha, planting_date=field.planting_date, reference_date=today,
        season=SEASON_CANONICAL.get(season.lower(), season.lower()), lat=lat, lon=lon,
    )
    out = forecaster.forecast(feats=feats, crop=field.crop, season=season, year=year)

    # (field, season, year) is unique. Re-running a forecast for the same
    # field and season is an ordinary thing to do - the weather has moved on -
    # so the existing row is updated in place instead of the insert failing
    # on the unique constraint.
    rec = await session.scalar(
        select(YieldForecast).where(
            YieldForecast.field_id == field_id,
            YieldForecast.season == season,
            YieldForecast.year == year,
        )
    )
    if rec is None:
        rec = YieldForecast(
            field_id=field_id, crop=field.crop, season=season, year=year,
            model_name="yield_lgbm", model_version=out.model_version,
            predicted_t_ha=out.predicted_t_ha, interval_lo=out.interval_lo,
            interval_hi=out.interval_hi, features=feats,
        )
        session.add(rec)
    else:
        rec.crop = field.crop
        rec.model_name = "yield_lgbm"
        rec.model_version = out.model_version
        rec.predicted_t_ha = out.predicted_t_ha
        rec.interval_lo = out.interval_lo
        rec.interval_hi = out.interval_hi
        rec.features = feats
    await session.flush()

    return YieldForecastOut(
        id=rec.id, field_id=field_id, crop=out.crop, season=out.season, year=out.year,
        predicted_t_ha=out.predicted_t_ha, interval_lo=out.interval_lo,
        interval_hi=out.interval_hi, model_version=out.model_version,
        feature_contributions=out.feature_contributions,
    )


@router.get("/history")
async def history(session: SessionDep, user: CurrentUser, limit: int = 20) -> list[dict]:
    rows = await session.scalars(
        select(YieldForecast)
        .join(Field, Field.id == YieldForecast.field_id)
        .order_by(YieldForecast.created_at.desc())
        .limit(limit)
    )
    return [
        {
            "id": r.id, "field_id": r.field_id, "crop": r.crop, "season": r.season,
            "year": r.year, "predicted_t_ha": r.predicted_t_ha,
            "interval": [r.interval_lo, r.interval_hi], "created_at": r.created_at,
        }
        for r in rows
    ]
