from __future__ import annotations

from fastapi import APIRouter
from sqlalchemy import select

from app.api.deps import CurrentUser, SessionDep
from app.ml.inference.schemes import match_schemes
from app.models.farmer import Farmer
from app.models.scheme import Scheme
from app.schemas.prediction import SchemeMatchOut

router = APIRouter(prefix="/schemes", tags=["schemes"])


def _profile_from_farmer(farmer: Farmer) -> dict:
    return {
        "state": farmer.state,
        "district": farmer.district,
        "land_area_ha": farmer.land_area_ha,
        "language": farmer.language,
        "has_mobile": bool(farmer.phone),
        "has_bank_account": None,
        "has_soil_card": None,
        "distance_to_kvk_km": None,
        "previously_benefited": None,
    }


@router.get("/match", response_model=list[SchemeMatchOut])
async def match(session: SessionDep, user: CurrentUser, state: str | None = None) -> list[SchemeMatchOut]:
    farmer = await session.scalar(select(Farmer).where(Farmer.user_id == user.id))
    if farmer is None:
        return []
    profile = _profile_from_farmer(farmer)
    if state:
        profile["state"] = state

    rows = await session.scalars(select(Scheme).where(Scheme.is_active.is_(True)))
    schemes = [
        {
            "id": s.id, "code": s.code, "name": s.name, "benefit": s.benefit,
            "apply_url": s.apply_url, "eligibility_rules": s.eligibility_rules,
            "is_active": s.is_active,
        }
        for s in rows
    ]
    outcomes = match_schemes(profile, schemes)
    return [
        SchemeMatchOut(
            code=o.code, name=o.name, eligible=o.eligible, score=o.score,
            reasons=o.reasons, missing_requirements=o.missing_requirements,
            apply_url=o.apply_url, benefit=o.benefit,
        )
        for o in outcomes
    ]
