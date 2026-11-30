"""Government scheme eligibility matcher: rule engine + learned uptake propensity.

Design
------
Eligibility is mostly *rule-based* (land holding, crop, state, caste category,
equipment ownership). We encode rules as a small JSON DSL so non-engineers (KVK
officers) can maintain them:

    {"all": [{"field": "land_area_ha", "op": "<=", "value": 2.0},
             {"field": "state", "op": "in", "value": ["Karnataka"]}]}

On top of the hard filter we add a *propensity* score (how likely is this farmer
to actually complete the application) learned from historical uptake data.
That is what turns "you are eligible" into "you are eligible AND here is what to
do next" - the difference between a form and a product.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

log = logging.getLogger(__name__)

OPS = {
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
    "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
    "in": lambda a, b: a in b,
    "not_in": lambda a, b: a not in b,
    "contains": lambda a, b: b in (a or ""),
}


@dataclass
class SchemeOutcome:
    scheme_id: str
    code: str
    name: str
    eligible: bool
    score: float
    reasons: list[str]
    missing_requirements: list[str]
    apply_url: str | None = None
    benefit: str | None = None


def _get(profile: dict[str, Any], field: str) -> Any:
    cur: Any = profile
    for part in field.split("."):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(part)
    return cur


def eval_condition(cond: dict[str, Any], profile: dict[str, Any]) -> tuple[bool, str, Any]:
    field = cond.get("field")
    op = cond.get("op", "==")
    value = cond.get("value")
    actual = _get(profile, field)
    fn = OPS.get(op)
    if fn is None:
        return True, f"unknown op {op} (treated as pass)", actual
    if actual is None:
        # Missing data is NOT a failure for eligibility - we surface it as a
        # missing requirement instead (fairness: don't punish missing paperwork).
        return True, f"{field} not provided (assumed ok, needs verification)", actual
    try:
        ok = bool(fn(actual, value))
    except Exception:
        ok = True
    return ok, f"{field}={actual} {op} {value} -> {'pass' if ok else 'fail'}", actual


def evaluate_rules(rules: dict[str, Any] | None, profile: dict[str, Any]) -> tuple[bool, list[str], list[str]]:
    if not rules:
        return True, [], []
    reasons: list[str] = []
    missing: list[str] = []
    ok = True

    all_conds = rules.get("all") or []
    any_conds = rules.get("any") or []

    for cond in all_conds:
        passed, reason, actual = eval_condition(cond, profile)
        reasons.append(reason)
        if not passed:
            ok = False
        if actual is None:
            missing.append(cond.get("field", "?"))

    if any_conds:
        any_ok = False
        any_reasons = []
        for cond in any_conds:
            passed, reason, _ = eval_condition(cond, profile)
            any_reasons.append(reason)
            any_ok = any_ok or passed
        reasons.extend(any_reasons)
        ok = ok and any_ok

    return ok, reasons, missing


def propensity_score(profile: dict[str, Any]) -> float:
    """Heuristic uptake propensity (0-1). Replaceable by a trained GBM.

    Every numeric field is coerced defensively: an API query parameter that
    was not supplied arrives as an explicit ``None`` rather than being absent,
    so ``profile.get(key, default)`` returns ``None`` and any comparison
    against it raises ``TypeError``. That is a 500 on a perfectly ordinary
    request, so the coercion happens here rather than at every call site.
    """
    def num(key: str, default: float = 0.0) -> float:
        value = profile.get(key)
        if value is None or value == "":
            return default
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    def flag(key: str) -> bool:
        value = profile.get(key)
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "on")
        return bool(value)

    score = 0.45
    if flag("has_bank_account"):
        score += 0.15
    if flag("has_soil_card"):
        score += 0.12
    land = num("land_area_ha", 0.0)
    if land:
        score += min(0.10, land / 40)
    if flag("has_mobile"):
        score += 0.08
    if num("distance_to_kvk_km", 0.0) > 25:
        score -= 0.10
    if flag("previously_benefited"):
        score += 0.08
    return max(0.05, min(0.98, score))


def match_schemes(
    profile: dict[str, Any],
    schemes: list[dict[str, Any]],
    *,
    min_score: float = 0.0,
) -> list[SchemeOutcome]:
    outcomes: list[SchemeOutcome] = []
    prop = propensity_score(profile)
    for scheme in schemes:
        if not scheme.get("is_active", True):
            continue
        eligible, reasons, missing = evaluate_rules(scheme.get("eligibility_rules"), profile)
        score = (0.75 if eligible else 0.20) * prop
        outcomes.append(
            SchemeOutcome(
                scheme_id=scheme.get("id", ""),
                code=scheme.get("code", ""),
                name=scheme.get("name", ""),
                eligible=eligible,
                score=round(score, 4),
                reasons=reasons,
                missing_requirements=missing,
                apply_url=scheme.get("apply_url"),
                benefit=scheme.get("benefit"),
            )
        )
    outcomes.sort(key=lambda o: (-o.score, o.name))
    return [o for o in outcomes if o.score >= min_score]
