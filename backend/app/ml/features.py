"""Feature engineering shared by the yield forecaster and the scheme matcher."""
from __future__ import annotations

import math
from datetime import date
from typing import Any

import numpy as np

# Open-Meteo "agromet" variables: precipitation, temperature, radiation, wind.
WEATHER_KEYS = [
    "temp_max", "temp_min", "temp_mean", "precip_sum", "precip_days",
    "humidity_mean", "radiation_sum", "wind_max", "et0_sum", "gdd",
]


def gdd(tmax: float, tmin: float, base: float = 10.0) -> float:
    """Growing degree days - core phenology feature for cereal yield models."""
    return max(0.0, (tmax + tmin) / 2.0 - base)


def aggregate_weather(daily: list[dict[str, Any]]) -> dict[str, float]:
    """Seasonal aggregates from a daily weather series.

    The archive endpoint returns ``null`` for days it cannot fill, and a
    ``None`` in the list silently turns the whole numpy array into an object
    array (or into NaN), which then poisons every downstream feature - the
    forecast still returns a number, just a meaningless one. Missing days are
    therefore coerced to 0.0 (and to the climatological 60 % for humidity)
    before any aggregation happens.
    """
    if not daily:
        return dict.fromkeys(WEATHER_KEYS, 0.0)

    def series(key: str, default: float = 0.0) -> np.ndarray:
        values = []
        for d in daily:
            v = d.get(key, default)
            if v is None or isinstance(v, bool) or not isinstance(v, (int, float)):
                v = default
            f = float(v)
            values.append(0.0 if math.isnan(f) or math.isinf(f) else f)
        return np.array(values, dtype=np.float64)

    tmax = series("temperature_2m_max")
    tmin = series("temperature_2m_min")
    precip = series("precipitation_sum")
    rh = series("relative_humidity_2m_mean", 60.0)
    rad = series("shortwave_radiation_sum")
    wind = series("wind_speed_10m_max")
    et0 = series("et0_fao_evapotranspiration")
    return {
        "temp_max": float(tmax.max()),
        "temp_min": float(tmin.min()),
        "temp_mean": float(tmax.mean()),
        "precip_sum": float(precip.sum()),
        "precip_days": float((precip > 1.0).sum()),
        "humidity_mean": float(rh.mean()),
        "radiation_sum": float(rad.sum()),
        "wind_max": float(wind.max()),
        "et0_sum": float(et0.sum()),
        "gdd": float(sum(gdd(a, b) for a, b in zip(tmax, tmin, strict=False))),
    }


def ndvi_features(series: list[tuple[date, float]]) -> dict[str, float]:
    """Turn an NDVI time-series into curve-shape features."""
    if not series:
        return {"ndvi_mean": 0.0, "ndvi_max": 0.0, "ndvi_slope": 0.0, "ndvi_std": 0.0, "ndvi_area": 0.0}
    vals = np.array([v for _, v in series], dtype=np.float64)
    x = np.arange(len(vals), dtype=np.float64)
    slope = float(np.polyfit(x, vals, 1)[0]) if len(vals) > 1 else 0.0
    return {
        "ndvi_mean": float(vals.mean()),
        "ndvi_max": float(vals.max()),
        "ndvi_slope": slope,
        "ndvi_std": float(vals.std()),
        "ndvi_area": float(vals.sum()),
    }


def build_feature_vector(
    *,
    weather: dict[str, float],
    ndvi: dict[str, float],
    soil: dict[str, float] | None,
    crop: str,
    area_ha: float,
    planting_date: date | None,
    reference_date: date | None = None,
    season: str | None = None,
    lat: float | None = None,
    lon: float | None = None,
    crop_mean_yield: float | None = None,
) -> dict[str, float]:
    """Build the live-request feature vector.

    The keys produced here are exactly the canonical names used at training
    time (`YIELD_FEATURES`), plus the remote-sensing and soil covariates that
    only exist for a live field. The model selects the subset it was trained
    on from its artifact, so the two sides cannot drift apart silently.
    """
    soil = soil or {}
    ref = reference_date or date.today()
    # Every canonical key is present, even when the underlying observation is
    # missing. A key that is simply absent from the dict is indistinguishable
    # from "not applicable" to the caller and would silently shift the
    # feature vector relative to the training matrix.
    feats: dict[str, float] = {f"w_{k}": 0.0 for k in WEATHER_KEYS}
    feats.update({f"n_{k}": 0.0 for k in NDVI_KEYS})
    feats.update({f"s_{k}": 0.0 for k in SOIL_KEYS})
    feats.update({f"w_{k}": float(v) for k, v in weather.items()
                  if isinstance(v, (int, float))})
    feats.update({f"n_{k}": float(v) for k, v in ndvi.items()
                  if isinstance(v, (int, float))})
    feats.update({f"s_{k}": float(v) for k, v in soil.items() if isinstance(v, (int, float))})
    feats["area_ha"] = float(area_ha)
    feats["lat"] = float(lat) if lat is not None else 0.0
    feats["lon"] = float(lon) if lon is not None else 0.0
    feats.update(crop_onehot(crop))
    feats.update(season_onehot(season))
    if planting_date:
        feats["days_since_planting"] = float((ref - planting_date).days)
        feats["sow_month_sin"] = float(math.sin(2 * math.pi * planting_date.month / 12))
        feats["sow_month_cos"] = float(math.cos(2 * math.pi * planting_date.month / 12))
    else:
        feats["days_since_planting"] = 0.0
        feats["sow_month_sin"] = 0.0
        feats["sow_month_cos"] = 1.0
    feats["crop_mean_yield"] = float(crop_mean_yield) if crop_mean_yield is not None else 0.0
    # A single non-finite value would poison the feature matrix (and produce
    # invalid JSON such as `NaN` when the vector is persisted), so the vector
    # is sanitised at this single choke point.
    return {k: (v if math.isfinite(v) else 0.0) for k, v in feats.items()}


SEASON_ONEHOT_KEYS = ["kharif", "rabi", "summer", "winter", "autumn", "whole_year"]
CROP_ONEHOT_KEYS = ["rice", "wheat", "cotton", "maize", "other"]
NDVI_KEYS = ["ndvi_mean", "ndvi_max", "ndvi_slope", "ndvi_std", "ndvi_area"]
SOIL_KEYS = ["ph", "ec_ds_m", "organic_carbon_pct", "n_ppm", "p_ppm", "k_ppm", "s_ppm"]

# Canonical sowing month per season (the month the crop goes in the ground).
SEASON_SOW_MONTH = {
    "kharif": 6,
    "rabi": 11,
    "summer": 3,
    "winter": 10,
    "autumn": 8,
    "whole year": 1,
}


def season_onehot(season: str | None) -> dict[str, float]:
    """One-hot encode the cropping season."""
    s = (season or "").strip().lower()
    out = {f"season_{k.replace(' ', '_')}": 0.0 for k in SEASON_ONEHOT_KEYS}
    key = f"season_{s.replace(' ', '_')}"
    if key in out:
        out[key] = 1.0
    return out


def crop_onehot(crop: str | None) -> dict[str, float]:
    """One-hot encode the crop into the four staples plus an 'other' bucket.

    The district production dataset covers 93 crops, so a full one-hot would be
    unwieldy. The *identity* of the rarer crops is carried by
    ``crop_mean_yield`` (a target-encoded mean computed on the training fold
    only); this one-hot captures the staples that dominate acreage.
    """
    c = (crop or "").strip().lower()
    out = {f"crop_{k}": 0.0 for k in CROP_ONEHOT_KEYS}
    if c in ("maize", "corn"):
        out["crop_maize"] = 1.0
    elif f"crop_{c}" in out:
        out[f"crop_{c}"] = 1.0
    else:
        out["crop_other"] = 1.0
    return out


# The feature space the yield model is *trained* in. Every one of these is
# derivable both from a historical district-production row and from a live
# API request - that symmetry is what makes the trained model usable at
# serving time.
#
#   w_*        seasonal weather aggregates (ERA5 / Open-Meteo)
#   area_ha    harvested area
#   lat/lon    agro-climatic gradient
#   crop_*     one-hot for the staples
#   season_*   one-hot for the cropping season
#   sow_*      sowing-date encodings
#   crop_mean_yield  target-encoded crop productivity (training-fold means)
#
# `days_since_planting` is deliberately NOT in the training space: the
# production corpus records *completed* seasons, so elapsed-since-sowing is
# constant there, while a live request carries a mid-season value. A feature
# that is constant in training teaches the model nothing and then shifts under
# it at serving time - so it stays in the serving space only.
YIELD_FEATURES: list[str] = (
    [f"w_{k}" for k in WEATHER_KEYS]
    + ["area_ha", "lat", "lon"]
    + [f"crop_{k}" for k in CROP_ONEHOT_KEYS]
    + [f"season_{k}" for k in SEASON_ONEHOT_KEYS]
    + ["sow_month_sin", "sow_month_cos", "crop_mean_yield"]
)

# The *serving* space is a superset: it also carries the remote-sensing and
# soil covariates that only exist for live fields. The model consumes the
# subset recorded in its artifact (`feature_order`), so a feature that was not
# available at training time is simply never consulted.
FEATURE_ORDER: list[str] = (
    YIELD_FEATURES
    + ["days_since_planting"]
    + [f"n_{k}" for k in NDVI_KEYS]
    + [f"s_{k}" for k in SOIL_KEYS]
)

# Maps a canonical `w_*` feature onto the column that holds it in the
# district-production dataset (scripts/prepare_yield_data.py).
DATASET_WEATHER_COLUMNS: dict[str, str] = {
    "w_temp_max": "t_max_mean",
    "w_temp_min": "t_min_mean",
    "w_temp_mean": "t_mean",
    "w_precip_sum": "rain_total",
    "w_precip_days": "rain_days",
    "w_humidity_mean": "rh_mean",
    "w_radiation_sum": "radiation_sum",
    "w_wind_max": "wind_max",
    "w_et0_sum": "et0_total",
    "w_gdd": "gdd10",
}


def features_from_dataset_row(row: dict[str, Any]) -> dict[str, float]:
    """Map one district-production row into the canonical feature space.

    This is the training-side twin of `build_feature_vector`: both produce a
    dictionary keyed by the same canonical names, so the matrix the model is
    fitted on and the vector the API sends are directly comparable.
    """
    def num(key: str, default: float = 0.0) -> float:
        v = row.get(key)
        if v is None or v == "":
            return default
        try:
            f = float(v)
        except (TypeError, ValueError):
            return default
        return default if math.isnan(f) or math.isinf(f) else f

    feats: dict[str, float] = {f"w_{k}": 0.0 for k in WEATHER_KEYS}
    for canon, column in DATASET_WEATHER_COLUMNS.items():
        feats[canon] = num(column)

    feats["area_ha"] = num("area_ha")
    feats["lat"] = num("lat")
    feats["lon"] = num("lon")
    feats.update(crop_onehot(row.get("crop")))
    feats.update(season_onehot(row.get("season")))

    season = (row.get("season") or "").strip().lower()
    sow_month = SEASON_SOW_MONTH.get(season, 6)
    feats["days_since_planting"] = num("days_since_planting", 0.0)
    feats["sow_month_sin"] = float(math.sin(2 * math.pi * sow_month / 12))
    feats["sow_month_cos"] = float(math.cos(2 * math.pi * sow_month / 12))
    feats["crop_mean_yield"] = num("crop_mean_yield", 0.0)
    return feats
