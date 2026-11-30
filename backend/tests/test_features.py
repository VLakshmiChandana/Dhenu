from datetime import date

from app.ml.features import aggregate_weather, build_feature_vector, gdd, ndvi_features


def test_gdd_floors_at_zero():
    assert gdd(5, 2, base=10) == 0.0
    assert gdd(30, 20, base=10) == 15.0


def test_aggregate_weather_handles_empty():
    assert aggregate_weather([])["precip_sum"] == 0.0


def test_aggregate_weather_sums():
    daily = [
        {"temperature_2m_max": 30, "temperature_2m_min": 20, "precipitation_sum": 5.0,
         "relative_humidity_2m_mean": 60, "shortwave_radiation_sum": 100.0,
         "wind_speed_10m_max": 12, "et0_fao_evapotranspiration": 3.0},
        {"temperature_2m_max": 32, "temperature_2m_min": 22, "precipitation_sum": 7.0,
         "relative_humidity_2m_mean": 70, "shortwave_radiation_sum": 120.0,
         "wind_speed_10m_max": 18, "et0_fao_evapotranspiration": 4.0},
    ]
    agg = aggregate_weather(daily)
    assert agg["precip_sum"] == 12.0
    assert agg["precip_days"] == 2
    assert agg["gdd"] > 0


def test_ndvi_features_on_empty_series():
    f = ndvi_features([])
    assert f["ndvi_mean"] == 0.0


def test_build_feature_vector_is_stable():
    feats = build_feature_vector(
        weather={"precip_sum": 100.0}, ndvi={"ndvi_mean": 0.6}, soil={"ph": 6.5},
        crop="rice", area_ha=1.5, planting_date=date(2025, 6, 1),
        reference_date=date(2025, 7, 1),
    )
    assert feats["crop_rice"] == 1.0
    assert feats["crop_wheat"] == 0.0
    assert feats["days_since_planting"] == 30.0
    assert feats["s_ph"] == 6.5
