from __future__ import annotations

from fastapi import APIRouter, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.api.deps import CurrentUser, SessionDep
from app.models.farmer import Farmer, Field, SoilSample
from app.models.prediction import NdviPoint
from app.schemas.farmer import FieldCreate, FieldOut, SoilSampleIn, SoilSampleOut
from app.schemas.prediction import NdviPointOut

router = APIRouter(prefix="/farmers", tags=["farmers"])


async def _farmer_for(session: SessionDep, user: CurrentUser) -> Farmer:
    farmer = await session.scalar(select(Farmer).where(Farmer.user_id == user.id))
    if farmer is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Farmer profile not found")
    return farmer


@router.get("/me", response_model=dict)
async def my_profile(session: SessionDep, user: CurrentUser) -> dict:
    farmer = await session.scalar(select(Farmer).where(Farmer.user_id == user.id))
    fields = []
    if farmer:
        rows = await session.scalars(
            select(Field).where(Field.farmer_id == farmer.id).order_by(Field.created_at.desc())
        )
        fields = [{"id": f.id, "name": f.name, "area_ha": f.area_ha, "crop": f.crop} for f in rows]
    return {
        "farmer": {
            "id": farmer.id if farmer else None,
            "full_name": farmer.full_name if farmer else user.full_name,
            "village": farmer.village if farmer else None,
            "district": farmer.district if farmer else None,
            "state": farmer.state if farmer else None,
            "land_area_ha": farmer.land_area_ha if farmer else None,
            "language": farmer.language if farmer else "en",
        },
        "fields": fields,
    }


@router.post("/fields", response_model=FieldOut, status_code=status.HTTP_201_CREATED)
async def create_field(payload: FieldCreate, session: SessionDep, user: CurrentUser) -> Field:
    farmer = await _farmer_for(session, user)
    field = Field(
        farmer_id=farmer.id,
        name=payload.name,
        area_ha=payload.area_ha,
        crop=payload.crop,
        variety=payload.variety,
        planting_date=payload.planting_date,
        harvest_date=payload.harvest_date,
        soil_type=payload.soil_type,
        irrigation_type=payload.irrigation_type,
        geojson=payload.geojson,
    )
    session.add(field)
    await session.flush()
    return field


@router.get("/fields", response_model=list[FieldOut])
async def list_fields(session: SessionDep, user: CurrentUser) -> list[Field]:
    farmer = await _farmer_for(session, user)
    rows = await session.scalars(
        select(Field).where(Field.farmer_id == farmer.id).order_by(Field.created_at.desc())
    )
    return list(rows)


@router.get("/fields/{field_id}", response_model=FieldOut)
async def get_field(field_id: str, session: SessionDep, user: CurrentUser) -> Field:
    field = await session.scalar(
        select(Field).where(Field.id == field_id).options(selectinload(Field.farmer))
    )
    if field is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Field not found")
    if field.farmer.user_id != user.id and user.role.value not in {"admin", "agro_officer"}:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Not your field")
    return field


@router.post("/fields/{field_id}/soil", response_model=SoilSampleOut, status_code=status.HTTP_201_CREATED)
async def add_soil(field_id: str, payload: SoilSampleIn, session: SessionDep, user: CurrentUser) -> SoilSample:
    field = await session.scalar(select(Field).where(Field.id == field_id))
    if field is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Field not found")
    if field.farmer_id != await _farmer_id(session, user):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Not your field")
    sample = SoilSample(field_id=field_id, **payload.model_dump())
    session.add(sample)
    await session.flush()
    return sample


async def _farmer_id(session: SessionDep, user: CurrentUser) -> str:
    farmer = await session.scalar(select(Farmer).where(Farmer.user_id == user.id))
    return farmer.id if farmer else ""


@router.get("/fields/{field_id}/soil", response_model=list[SoilSampleOut])
async def list_soil(field_id: str, session: SessionDep, user: CurrentUser) -> list[SoilSample]:
    rows = await session.scalars(
        select(SoilSample).where(SoilSample.field_id == field_id).order_by(SoilSample.sampled_at.desc())
    )
    return list(rows)


@router.get("/fields/{field_id}/ndvi", response_model=list[NdviPointOut])
async def ndvi_series(field_id: str, session: SessionDep, user: CurrentUser) -> list[NdviPoint]:
    rows = await session.scalars(
        select(NdviPoint).where(NdviPoint.field_id == field_id).order_by(NdviPoint.observed_on)
    )
    return list(rows)
