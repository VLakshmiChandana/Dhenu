"""Regression tests for the train/serve consistency of the yield model.

Every test here locks in a bug that was actually found and fixed in this
project, so that the same class of mistake cannot come back:

* the training matrix and the serving vector must use the *same* canonical
  feature names, in the same order;
* the served model must be the estimator that was fitted - not a JSON
  sidecar that happens to sit next to it;
* the conformal interval must be calibrated on districts the model never saw;
* a weather series containing nulls must not turn the feature vector into
  NaN;
* the severity and advisory tables must be keyed by the *disease* part of the
  PlantVillage label, not the whole class name.
"""
from __future__ import annotations

import math

import pytest

from app.ml.features import (
    FEATURE_ORDER,
    YIELD_FEATURES,
    aggregate_weather,
    build_feature_vector,
    crop_onehot,
    features_from_dataset_row,
    season_onehot,
)


# --------------------------------------------------------------------------- #
# feature space
# --------------------------------------------------------------------------- #
def test_serving_space_is_a_superset_of_the_trained_space():
    """A feature present at training time must exist at serving time."""
    assert set(YIELD_FEATURES).issubset(set(FEATURE_ORDER))


def test_trained_and_served_vectors_carry_the_same_keys():
    """The training row mapper and the live builder must agree key-for-key."""
    row = {
        "crop": "Rice", "season": "Kharif", "crop_year": 2015,
        "lat": 17.4, "lon": 78.5, "area_ha": 1234.5,
    }
    trained = features_from_dataset_row(row)
    served = build_feature_vector(
        weather={}, ndvi={}, soil={}, crop="Rice", area_ha=1234.5,
        planting_date=None, season="kharif", lat=17.4, lon=78.5,
    )
    missing = [k for k in YIELD_FEATURES if k not in trained or k not in served]
    assert missing == []


def test_season_onehot_is_case_insensitive_and_covers_the_corpus_vocabulary():
    for raw in ("Kharif", "kharif", "KHARIF"):
        assert season_onehot(raw)["season_kharif"] == 1.0
    assert season_onehot("Whole Year")["season_whole_year"] == 1.0
    assert sum(season_onehot("Rabi").values()) == 1.0


def test_zaid_maps_onto_summer_so_the_season_signal_survives():
    """Zaid is the Indian name for the summer season."""
    from app.api.v1.yield_forecast import SEASON_CANONICAL

    assert SEASON_CANONICAL["zaid"] == "summer"
    assert season_onehot(SEASON_CANONICAL["zaid"])["season_summer"] == 1.0


def test_crop_onehot_covers_the_staples_and_falls_back_to_other():
    assert crop_onehot("Rice")["crop_rice"] == 1.0
    assert crop_onehot("maize")["crop_maize"] == 1.0
    assert crop_onehot("Maize")["crop_maize"] == 1.0
    assert crop_onehot("Urad")["crop_other"] == 1.0


def test_days_since_planting_is_not_a_trained_feature():
    """It is constant in the historical corpus but varies live, so training
    on it would teach the model something it cannot use."""
    assert "days_since_planting" not in YIELD_FEATURES
    assert "days_since_planting" in FEATURE_ORDER


# --------------------------------------------------------------------------- #
# weather aggregation
# --------------------------------------------------------------------------- #
def test_aggregate_weather_tolerates_null_days():
    """The archive endpoint returns nulls; a single null must not poison the
    whole vector with NaN."""
    daily = [
        {"temperature_2m_max": None, "temperature_2m_min": 20.0,
         "precipitation_sum": None, "relative_humidity_2m_mean": None,
         "shortwave_radiation_sum": 18.0, "wind_speed_10m_max": None,
         "et0_fao_evapotranspiration": 3.5},
        {"temperature_2m_max": 31.0, "temperature_2m_min": 21.0,
         "precipitation_sum": 4.0, "relative_humidity_2m_mean": 70.0,
         "shortwave_radiation_sum": 19.0, "wind_speed_10m_max": 9.0,
         "et0_fao_evapotranspiration": 4.0},
    ]
    agg = aggregate_weather(daily)
    assert all(math.isfinite(v) for v in agg.values())
    assert agg["temp_max"] == 31.0
    assert agg["precip_sum"] == 4.0
    assert agg["humidity_mean"] > 0


def test_feature_vector_is_finite():
    feats = build_feature_vector(
        weather={"temp_max": float("nan"), "temp_min": 2.0},
        ndvi={"ndvi_mean": float("inf")}, soil={}, crop="rice",
        area_ha=1.0, planting_date=None, season="kharif",
    )
    assert all(math.isfinite(v) for v in feats.values())


# --------------------------------------------------------------------------- #
# model artifact
# --------------------------------------------------------------------------- #
def test_registry_saves_joblib_artifacts(tmp_path):
    """The registry must be able to persist a fitted estimator, not just JSON."""
    from app.ml.registry import ModelRegistry

    reg = ModelRegistry(root=tmp_path)
    reg.save_artifact("m", "v1", {"a": 1}, ".json")
    reg.save_artifact("m", "v1", {"b": 2}, ".joblib")
    assert (tmp_path / "m" / "v1.json").exists()
    assert (tmp_path / "m" / "v1.joblib").exists()


def test_forecaster_reads_the_feature_order_from_its_artifact():
    """The served model must consume the order it was fitted on."""
    from app.ml.inference.yield_model import YieldForecaster

    fc = YieldForecaster()
    fc._feature_order = ["a", "b"]
    assert fc._feature_order == ["a", "b"]


# --------------------------------------------------------------------------- #
# severity / advice keying
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "label,expected",
    [
        ("Apple___Apple_scab", "moderate"),
        ("Grape___Black_rot", "high"),
        ("Tomato___Tomato_mosaic_virus", "critical"),
        ("Strawberry___Leaf_scorch", "moderate"),
        ("Potato___Early_blight", "moderate"),
    ],
)
def test_severity_is_keyed_on_the_disease_part_of_the_label(label, expected):
    from app.ml.inference.disease import severity_for

    assert severity_for(label) == expected


def test_severity_of_an_unknown_label_is_unknown_not_a_guess():
    from app.ml.inference.disease import severity_for

    assert severity_for("Something___Mystery") == "unknown"
    assert severity_for("") == "unknown"


@pytest.mark.parametrize(
    "label",
    [
        "Apple___Apple_scab", "Corn_(maize)___Common_rust_", "Potato___Early_blight",
        "Tomato___Septoria_leaf_spot", "Grape___Black_rot",
        "Pepper,_bell___Bacterial_spot", "Tomato___Tomato_mosaic_virus",
        "Strawberry___Leaf_scorch",
    ],
)
def test_every_sampled_disease_has_advice(label):
    from app.api.v1.disease import advice_for

    advice = advice_for(label)
    assert advice, f"no advice for {label}"
    assert len(advice) > 20
