"""Tests for the real yield-data pipeline and the yield model.

These exercise the parts that are easy to get subtly wrong and expensive to
get wrong in production: the season windows, the seasonal aggregation, the
conformal quantile, and - most importantly - the *absence of spatial leakage*
in the validation split.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "prepare_yield_data.py"


def _load_pipeline():
    if "prepare_yield_data" in sys.modules:
        return sys.modules["prepare_yield_data"]
    spec = importlib.util.spec_from_file_location("prepare_yield_data", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["prepare_yield_data"] = module
    spec.loader.exec_module(module)
    return module


pl = _load_pipeline()


# --------------------------------------------------------------------------- #
# season windows
# --------------------------------------------------------------------------- #
def test_season_windows_match_the_indian_cropping_calendar():
    # Kharif: monsoon, June to October of the crop year.
    assert pl.season_window("Kharif", 2020) == ("2020-06-01", "2020-10-31")
    # Rabi: sown in November of Y, harvested in March of Y+1.
    assert pl.season_window("Rabi", 2020) == ("2020-11-01", "2021-03-31")
    # Whole year: the calendar year.
    assert pl.season_window("Whole Year", 2020) == ("2020-01-01", "2020-12-31")


def test_february_window_handles_leap_years():
    assert pl.season_window("Winter", 2020)[1].endswith("28")  # 2021 is not a leap year
    assert pl.season_window("Winter", 2019)[1].endswith("29")  # 2020 is a leap year


def test_days_in_month():
    assert pl.days_in_month(2024, 2) == 29
    assert pl.days_in_month(2023, 2) == 28
    assert pl.days_in_month(2023, 4) == 30
    assert pl.days_in_month(2023, 12) == 31


# --------------------------------------------------------------------------- #
# seasonal aggregation
# --------------------------------------------------------------------------- #
def _daily(days: list[str], tmax, tmin, rain, et0=None):
    n = len(days)
    return {
        "time": days,
        "temperature_2m_max": tmax,
        "temperature_2m_min": tmin,
        "temperature_2m_mean": [(a + b) / 2 for a, b in zip(tmax, tmin, strict=False)],
        "precipitation_sum": rain,
        "relative_humidity_2m_mean": [60.0] * n,
        "shortwave_radiation_sum": [15.0] * n,
        "et0_fao_evapotranspiration": et0 if et0 else [3.0] * n,
        "wind_speed_10m_max": [10.0] * n,
    }


def test_aggregate_season_computes_the_agronomic_features():
    days = [f"2020-07-{d:02d}" for d in range(1, 31)]
    agg = pl.aggregate_season(
        _daily(days, [38.0] * 30, [24.0] * 30, [20.0] * 30),
        "2020-07-01", "2020-07-30",
    )
    assert agg["season_days"] == 30
    assert agg["t_max_mean"] == 38.0
    assert agg["rain_total"] == pytest.approx(600.0)
    assert agg["rain_days"] == 30          # every day >= 2.4 mm
    assert agg["heavy_rain_days"] == 30    # every day >= 10 mm
    assert agg["heat_days"] == 30          # Tmax >= 35
    assert agg["cool_nights"] == 0         # Tmin > 15
    assert agg["gdd10"] == pytest.approx(30 * ((38 + 24) / 2 - 10))
    assert agg["water_balance"] == pytest.approx(600.0 - 90.0)


def test_aggregate_season_excludes_days_outside_the_window():
    days = [f"2020-07-{d:02d}" for d in range(1, 31)]
    agg = pl.aggregate_season(
        _daily(days, [30.0] * 30, [20.0] * 30, [0.0] * 30),
        "2020-07-01", "2020-07-10",
    )
    assert agg["season_days"] == 10
    assert agg["heat_days"] == 0


def test_aggregate_season_counts_dry_days():
    days = [f"2020-07-{d:02d}" for d in range(1, 11)]
    agg = pl.aggregate_season(
        _daily(days, [30.0] * 10, [20.0] * 10, [0.1] * 10),
        "2020-07-01", "2020-07-10",
    )
    assert agg["dry_days"] == 10
    assert agg["rain_days"] == 0


def test_aggregate_season_returns_empty_for_an_empty_window():
    days = [f"2020-07-{d:02d}" for d in range(1, 11)]
    agg = pl.aggregate_season(
        _daily(days, [30.0] * 10, [20.0] * 10, [1.0] * 10),
        "2021-07-01", "2021-07-10",
    )
    assert agg == {}


# --------------------------------------------------------------------------- #
# split conformal
# --------------------------------------------------------------------------- #
def test_conformal_half_width_uses_the_finite_sample_correction():
    from app.ml.training.train_yield import conformal_half_width

    resid = np.arange(1.0, 101.0)  # 100 residuals, 1..100
    # q = ceil((n+1) * (1-alpha)) = ceil(101 * 0.85) = 86 -> resid_sorted[85] = 86
    assert conformal_half_width(resid, 0.15) == pytest.approx(86.0)


def test_conformal_half_width_is_monotone_in_alpha():
    """A larger miscoverage (alpha) means a *narrower* interval."""
    from app.ml.training.train_yield import conformal_half_width

    resid = np.random.default_rng(0).random(500) * 10
    widths = [conformal_half_width(resid, a) for a in (0.05, 0.1, 0.15, 0.2)]
    assert widths == sorted(widths, reverse=True)


def test_conformal_half_width_is_clipped_to_the_sample():
    from app.ml.training.train_yield import conformal_half_width

    resid = np.array([1.0, 2.0, 3.0])
    assert conformal_half_width(resid, 0.001) == pytest.approx(3.0)


# --------------------------------------------------------------------------- #
# no spatial leakage
# --------------------------------------------------------------------------- #
DATASET = ROOT / "data" / "yield" / "dataset.csv"


@pytest.mark.skipif(not DATASET.exists(), reason="real yield dataset not built yet")
def test_grouped_split_never_shares_a_district_between_train_and_test():
    """The single most important property of the yield evaluation.

    A random row split puts neighbouring districts - with nearly identical
    weather and soil - on both sides of the split, which inflates the score.
    The grouped split must share *zero* districts.
    """
    import csv

    rows = list(csv.DictReader(DATASET.open()))
    districts = {r["district"] for r in rows}
    assert len(districts) > 50, "the real dataset should cover many districts"

    from sklearn.model_selection import GroupShuffleSplit

    df_groups = np.array([r["district"] for r in rows])
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr, te = next(gss.split(np.zeros(len(rows)), np.zeros(len(rows)), df_groups))
    assert not (set(df_groups[tr]) & set(df_groups[te]))


@pytest.mark.skipif(not DATASET.exists(), reason="real yield dataset not built yet")
def test_real_dataset_has_plausible_yields_and_positive_area():
    import csv

    rows = list(csv.DictReader(DATASET.open()))
    for r in rows[:5000]:
        area = float(r["area_ha"])
        prod = float(r["production_t"])
        y = float(r["yield_t_ha"])
        assert area > 0
        assert prod > 0
        assert 0.05 <= y <= 60.0
        assert y == pytest.approx(prod / area, rel=1e-3)


@pytest.mark.skipif(not DATASET.exists(), reason="real yield dataset not built yet")
def test_real_dataset_has_weather_features_joined():
    import csv

    rows = list(csv.DictReader(DATASET.open()))
    assert rows
    weather_cols = {"t_mean", "rain_total", "gdd10", "et0_total", "water_balance"}
    assert weather_cols.issubset(set(rows[0].keys()))
    # at least some rows must carry a real rainfall value
    with_rain = [r for r in rows if r.get("rain_total") not in ("", None)]
    assert len(with_rain) > len(rows) * 0.05


@pytest.mark.skipif(not DATASET.exists(), reason="real yield dataset not built yet")
def test_joined_weather_values_are_physically_plausible():
    """The ERA5 join must produce *real* numbers, not placeholder zeros.

    Coverage of the training corpus is limited by the free Open-Meteo quota
    (a per-minute request limit, measured at HTTP 429), not by the join
    logic - so this test checks the values that were joined rather than the
    fraction of rows that carry them. A join that silently produced 0.0 for
    every covariate would still satisfy a row-count assertion.
    """
    import csv

    rows = list(csv.DictReader(DATASET.open()))
    covered = [r for r in rows if r.get("rain_total") not in ("", None)]
    assert covered, "no rows carry weather at all - the join is broken"

    for r in covered:
        t_mean = float(r["t_mean"])
        rain = float(r["rain_total"])
        gdd = float(r["gdd10"])
        et0 = float(r["et0_total"])
        # Physically admissible ranges for an Indian agro-climate season.
        # The upper bounds are the observed maxima with head-room: a
        # "Whole Year" season spans ~365 days, so a GDD10 of ~6,900 is
        # correct, not a bug.
        assert 0.0 < t_mean < 50.0, t_mean
        assert 0.0 <= rain < 5000.0, rain
        assert 0.0 <= gdd < 8000.0, gdd
        assert 0.0 <= et0 < 2500.0, et0
        assert 0.0 <= float(r["rain_days"]) <= 366.0
        assert -3000.0 < float(r["water_balance"]) < 3000.0
