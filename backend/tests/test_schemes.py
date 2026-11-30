from app.ml.inference.schemes import evaluate_rules, match_schemes, propensity_score


def test_all_rule_passes():
    rules = {"all": [{"field": "land_area_ha", "op": "<=", "value": 2.0}]}
    ok, reasons, missing = evaluate_rules(rules, {"land_area_ha": 1.2})
    assert ok and not missing


def test_all_rule_fails():
    rules = {"all": [{"field": "land_area_ha", "op": "<=", "value": 2.0}]}
    ok, _, _ = evaluate_rules(rules, {"land_area_ha": 5.0})
    assert not ok


def test_missing_data_is_not_a_failure():
    rules = {"all": [{"field": "has_bank_account", "op": "==", "value": True}]}
    ok, _, missing = evaluate_rules(rules, {})
    assert ok
    assert missing == ["has_bank_account"]


def test_propensity_is_bounded():
    p = propensity_score({"has_bank_account": True, "has_soil_card": True, "land_area_ha": 10})
    assert 0.0 < p <= 1.0


def test_matching_sorts_by_score_and_filters_inactive():
    schemes = [
        {"id": "1", "code": "A", "name": "Small holder", "is_active": True,
         "eligibility_rules": {"all": [{"field": "land_area_ha", "op": "<=", "value": 2.0}]}},
        {"id": "2", "code": "B", "name": "Inactive", "is_active": False, "eligibility_rules": {}},
    ]
    out = match_schemes({"land_area_ha": 1.0}, schemes)
    assert len(out) == 1
    assert out[0].code == "A"
    assert out[0].eligible is True


def test_propensity_handles_explicit_none_values():
    """An unsupplied API query parameter arrives as an explicit ``None``.

    ``profile.get("distance_to_kvk_km", 0)`` returns ``None`` in that case
    (the key *is* present), so the comparison blew up with a TypeError and
    turned an ordinary request into a 500.
    """
    profile = {
        "distance_to_kvk_km": None,
        "land_area_ha": None,
        "has_bank_account": None,
        "has_soil_card": None,
        "has_mobile": None,
        "previously_benefited": None,
    }
    p = propensity_score(profile)
    assert 0.0 < p <= 1.0


def test_propensity_treats_string_booleans():
    """Query parameters arrive as strings; "false" must not read as truthy."""
    p_true = propensity_score({"has_bank_account": "true"})
    p_false = propensity_score({"has_bank_account": "false"})
    assert p_true > p_false


def test_propensity_is_robust_to_garbage_numbers():
    p = propensity_score({"land_area_ha": "not-a-number", "distance_to_kvk_km": "x"})
    assert 0.0 < p <= 1.0


def test_match_schemes_survives_a_none_filled_profile():
    schemes = [
        {"id": "1", "code": "A", "name": "Small holder", "is_active": True,
         "eligibility_rules": {"all": [{"field": "land_area_ha", "op": "<=", "value": 2.0}]}},
    ]
    out = match_schemes({"land_area_ha": None, "distance_to_kvk_km": None}, schemes)
    assert len(out) == 1
    assert 0.0 <= out[0].score <= 1.0
