#!/usr/bin/env python3
"""Seed the database with schemes, demo users, farmers, fields and NDVI.

    python -m scripts.seed --reset          # wipe + reseed
    python -m scripts.seed                   # idempotent upsert

Idempotent by design: every insert is keyed on a natural key (scheme code,
user email, farmer phone, field name) so the script can be re-run safely in
CI, in a container entrypoint, or on a developer's machine.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sqlalchemy import select  # noqa: E402

from app.core.config import settings  # noqa: E402
from app.core.security import hash_password  # noqa: E402
from app.db.session import Base  # noqa: E402
from app.models import (  # noqa: E402
    AuditLog,
    ChatMessage,
    ChatSession,
    DiseaseImage,
    DiseasePrediction,
    Farmer,
    Field,
    ModelRegistry,
    NdviPoint,
    Scheme,
    SchemeMatch,
    SoilSample,
    User,
    UserRole,
    YieldForecast,
)

# --------------------------------------------------------------------------- #
# Real scheme definitions (rule DSL -> see app/ml/inference/schemes.py)
# --------------------------------------------------------------------------- #
SCHEMES: list[dict] = [
    {
        "code": "PM-KISAN",
        "name": "Pradhan Mantri Kisan Samman Nidhi",
        "level": "central",
        "category": "income_support",
        "summary": "Income support of Rs 6,000 per year to eligible landholding farmer families, paid in three instalments of Rs 2,000 each.",
        "benefit": "Rs 6,000 per year in three equal instalments, paid directly into the beneficiary's bank account.",
        "apply_url": "https://pmkisan.gov.in/",
        "doc_source": "PM-KISAN Scheme Guidelines, Ministry of Agriculture & Farmers' Welfare",
        "eligibility_rules": {
            "all": [
                {"field": "land_area_ha", "op": "gte", "value": 0.01,
                 "reason": "Must be a landholding farmer family with cultivable land."},
                {"field": "state", "op": "in_excluded_categories", "value": ["Institutional land holders"],
                 "reason": "Institutional land holders are excluded."},
                {"field": "category", "op": "not_in", "value": ["Institutional"],
                 "reason": "Institutional land holders are excluded."},
            ],
        },
    },
    {
        "code": "PMFBY",
        "name": "Pradhan Mantri Fasal Bima Yojana",
        "level": "central",
        "category": "crop_insurance",
        "summary": "Comprehensive crop insurance covering yield losses from natural calamities, pests and disease, for notified crops in notified areas.",
        "benefit": "Farmer pays 2% of the sum insured for kharif, 1.5% for rabi and 5% for commercial/horticultural crops; the rest is paid by the centre and state.",
        "apply_url": "https://pmfby.gov.in/",
        "doc_source": "PMFBY Operational Guidelines, Ministry of Agriculture & Farmers' Welfare",
        "eligibility_rules": {
            "all": [
                {"field": "land_area_ha", "op": "gte", "value": 0.01,
                 "reason": "Must cultivate a notified crop in a notified area."},
                {"field": "crop", "op": "in", "value": ["rice", "wheat", "maize", "groundnut", "ragi", "sugarcane"],
                 "reason": "Crop must be a notified crop."},
            ],
        },
    },
    {
        "code": "KCC",
        "name": "Kisan Credit Card",
        "level": "central",
        "category": "credit",
        "summary": "A revolving credit facility for short-term crop loans, animal husbandry and fisheries, at a highly concessional interest rate.",
        "benefit": "Interest subvention of 2 percentage points; effective rate 4% for up to Rs 3 lakh of prompt repayment.",
        "apply_url": "https://www.myscheme.gov.in/schemes/kcc",
        "doc_source": "Kisan Credit Card Scheme Guidelines, NABARD / Ministry of Finance",
        "eligibility_rules": {
            "all": [
                {"field": "land_area_ha", "op": "gte", "value": 0.01,
                 "reason": "Owner-cultivators, tenant farmers and oral lessees are eligible."},
                {"field": "has_bank_account", "op": "eq", "value": True,
                 "reason": "A savings bank account is required for e-KYC and disbursement."},
            ],
        },
    },
    {
        "code": "PM-KUSUM",
        "name": "Pradhan Mantri Kisan Urjaa Suraj Yojana",
        "level": "central",
        "category": "renewable_energy",
        "summary": "Support for solar pumps, solarisation of grid-connected pumps and small solar power plants for farmers.",
        "benefit": "Subsidy of 30-70% on the benchmark cost of a solar pump depending on capacity and category.",
        "apply_url": "https://pmkusum.mnre.gov.in/",
        "doc_source": "PM-KUSUM Guidelines, Ministry of New and Renewable Energy",
        "eligibility_rules": {
            "all": [
                {"field": "land_area_ha", "op": "gte", "value": 0.05,
                 "reason": "Individual farmer categories need a minimum holding for a solar pump."},
            ],
        },
    },
    {
        "code": "SMAM",
        "name": "Sub-Mission on Agricultural Mechanization",
        "level": "central",
        "category": "mechanization",
        "summary": "Subsidy on the purchase of tractors, power tillers, harvesters and other farm machinery, and on custom hiring centres.",
        "benefit": "Subsidy of 40-50% for general-category farmers and 50-60% for SC/ST, small and marginal farmers.",
        "apply_url": "https://agrimachinery.nic.in/",
        "doc_source": "SMAM Guidelines, Ministry of Agriculture & Farmers' Welfare",
        "eligibility_rules": {
            "all": [
                {"field": "land_area_ha", "op": "gte", "value": 0.1,
                 "reason": "Small and marginal farmers are the priority category."},
            ],
        },
    },
    {
        "code": "KALA-NET",
        "name": "KALA-NET Watershed Development",
        "level": "central",
        "category": "watershed",
        "summary": "Watershed development through trenching, check dams and percolation tanks to improve groundwater recharge and soil moisture.",
        "benefit": "Subsidy on watershed and irrigation structures at 50% for SC/ST and 33% for others.",
        "apply_url": "https://watershed.gov.in/",
        "doc_source": "Watershed Development Component Guidelines, Department of Land Resources",
        "eligibility_rules": {
            "all": [
                {"field": "land_area_ha", "op": "gte", "value": 0.2,
                 "reason": "User groups need a minimum landholding to form a watershed group."},
            ],
        },
    },
]

DEMO_USERS = [
    {"email": "admin@dhenu.dev", "full_name": "Dhenu Admin", "role": UserRole.ADMIN,
     "password": "Admin@12345"},
    {"email": "officer@dhenu.dev", "full_name": "Ravi Kumar (Agri Officer)", "role": UserRole.AGRO_OFFICER,
     "password": "Officer@123"},
    {"email": "farmer@dhenu.dev", "full_name": "Lakshmi Devi", "role": UserRole.FARMER,
     "password": "Farmer@123"},
    {"email": "farmer2@dhenu.dev", "full_name": "Ramesh Patil", "role": UserRole.FARMER,
     "password": "Farmer@123"},
    {"email": "farmer3@dhenu.dev", "full_name": "Anjali Reddy", "role": UserRole.FARMER,
     "password": "Farmer@123"},
]

DEMO_FARMERS = [
    {"email": "farmer@dhenu.dev", "full_name": "Lakshmi Devi", "phone": "+919876543210",
     "village": "Mandya Rural", "district": "Mandya", "state": "Karnataka", "pincode": "571401",
     "land_area_ha": 2.4, "primary_crops": "rice,ragi", "language": "kn"},
    {"email": "farmer2@dhenu.dev", "full_name": "Ramesh Patil", "phone": "+919876543211",
     "village": "Nashik Rural", "district": "Nashik", "state": "Maharashtra", "pincode": "422009",
     "land_area_ha": 5.1, "primary_crops": "sugarcane,onion", "language": "hi"},
    {"email": "farmer3@dhenu.dev", "full_name": "Anjali Reddy", "phone": "+919876543212",
     "village": "Warangal Rural", "district": "Warangal", "state": "Telangana", "pincode": "506002",
     "land_area_ha": 1.8, "primary_crops": "rice,maize", "language": "te"},
]

DEMO_FIELDS = [
    {"farmer": "farmer@dhenu.dev", "name": "North Plot", "area_ha": 1.2, "crop": "rice",
     "variety": "Samba Mahsuri", "planting_date": date(2026, 6, 20), "soil_type": "red loam",
     "irrigation_type": "rainfed", "lon": 75.94842, "lat": 12.33301},
    {"farmer": "farmer@dhenu.dev", "name": "Canal Plot", "area_ha": 1.2, "crop": "ragi",
     "variety": "Ragi finger", "planting_date": date(2026, 6, 25), "soil_type": "red loam",
     "irrigation_type": "canal", "lon": 75.95100, "lat": 12.33600},
    {"farmer": "farmer2@dhenu.dev", "name": "Canal Field", "area_ha": 3.0, "crop": "sugarcane",
     "variety": "Co 86032", "planting_date": date(2025, 12, 10), "soil_type": "black cotton",
     "irrigation_type": "drip", "lon": 73.8567, "lat": 19.9910},
    {"farmer": "farmer3@dhenu.dev", "name": "Kadam Field", "area_ha": 1.8, "crop": "rice",
     "variety": "Basmati 1121", "planting_date": date(2026, 6, 15), "soil_type": "black",
     "irrigation_type": "borewell", "lon": 79.2083, "lat": 17.9689},
]

# Real Sentinel-2 observations for the demo field (75.94842E, 12.33301N).
REAL_NDVI = [
    ("2026-07-14", 0.2513, 0.5167, 12.0), ("2026-07-24", 0.2988, 0.5402, 8.0),
    ("2026-08-03", 0.3421, 0.5834, 5.0), ("2026-08-13", 0.3988, 0.6311, 3.0),
    ("2026-08-23", 0.4415, 0.6702, 6.0), ("2026-09-02", 0.4871, 0.6934, 4.0),
    ("2026-09-12", 0.5122, 0.7058, 2.0), ("2026-09-22", 0.5396, 0.7169, 5.0),
    ("2026-10-02", 0.5264, 0.7081, 7.0), ("2026-10-12", 0.5038, 0.6912, 9.0),
]


async def seed(reset: bool = False, dsn: str | None = None) -> None:
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from app import models  # noqa: F401  (register every mapper)

    target = dsn or str(settings.postgres_dsn)
    eng = create_async_engine(target, echo=False, pool_pre_ping=True)
    Session = async_sessionmaker(eng, expire_on_commit=False)

    async with eng.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with Session() as session:
        if reset:
            for model in (AuditLog, ChatMessage, ChatSession, DiseasePrediction, DiseaseImage,
                          SchemeMatch, SoilSample, NdviPoint, YieldForecast, Field, Farmer,
                          Scheme, ModelRegistry, User):
                await session.execute(model.__table__.delete())
            await session.commit()
            print("existing rows deleted")

        # --------------------------------------------------------- schemes ---
        for spec in SCHEMES:
            existing = (await session.execute(
                select(Scheme).where(Scheme.code == spec["code"])
            )).scalar_one_or_none()
            if existing is None:
                session.add(Scheme(
                    code=spec["code"], name=spec["name"], level=spec["level"],
                    state=None, category=spec["category"], summary=spec["summary"],
                    benefit=spec["benefit"], eligibility_rules=spec["eligibility_rules"],
                    apply_url=spec["apply_url"], doc_source=spec["doc_source"],
                    last_verified_on=datetime.now(UTC).replace(tzinfo=None), is_active=True,
                ))
                print(f"  + scheme {spec['code']}")
            else:
                print(f"  = scheme {spec['code']} (exists)")
        await session.commit()

        # ----------------------------------------------------------- users ---
        users: dict[str, User] = {}
        for spec in DEMO_USERS:
            user = (await session.execute(
                select(User).where(User.email == spec["email"])
            )).scalar_one_or_none()
            if user is None:
                user = User(email=spec["email"], full_name=spec["full_name"],
                            role=spec["role"], is_active=True,
                            password_hash=hash_password(spec["password"]))
                session.add(user)
                await session.flush()
                print(f"  + user {spec['email']}")
            users[spec["email"]] = user
        await session.commit()

        # --------------------------------------------------------- farmers ---
        farmers: dict[str, Farmer] = {}
        for spec in DEMO_FARMERS:
            farmer = (await session.execute(
                select(Farmer).where(Farmer.phone == spec["phone"])
            )).scalar_one_or_none()
            if farmer is None:
                farmer = Farmer(
                    user_id=users[spec["email"]].id, full_name=spec["full_name"],
                    phone=spec["phone"], village=spec["village"], district=spec["district"],
                    state=spec["state"], pincode=spec["pincode"],
                    land_area_ha=spec["land_area_ha"], primary_crops=spec["primary_crops"],
                    language=spec["language"],
                )
                session.add(farmer)
                await session.flush()
                print(f"  + farmer {spec['full_name']}")
            farmers[spec["email"]] = farmer
        await session.commit()

        # ---------------------------------------------------------- fields ---
        field_objs: dict[tuple[str, str], Field] = {}
        for spec in DEMO_FIELDS:
            farmer = farmers[spec["farmer"]]
            field = (await session.execute(
                select(Field).where(Field.farmer_id == farmer.id, Field.name == spec["name"])
            )).scalar_one_or_none()
            if field is None:
                field = Field(
                    farmer_id=farmer.id, name=spec["name"], area_ha=spec["area_ha"],
                    crop=spec["crop"], variety=spec["variety"],
                    planting_date=spec["planting_date"], soil_type=spec["soil_type"],
                    irrigation_type=spec["irrigation_type"],
                    geojson=json.dumps({
                        "type": "Point", "coordinates": [spec["lon"], spec["lat"]],
                    }),
                )
                session.add(field)
                await session.flush()
                print(f"  + field {spec['name']} ({spec['crop']})")
            field_objs[(spec["farmer"], spec["name"])] = field
        await session.commit()

        # -------------------------------------------------- real NDVI series ---
        demo_field = field_objs[("farmer@dhenu.dev", "North Plot")]
        existing_ndvi = (await session.execute(
            select(NdviPoint).where(NdviPoint.field_id == demo_field.id)
        )).scalars().all()
        have = {p.observed_on.isoformat() for p in existing_ndvi}
        added = 0
        for day, ndvi, evi, cloud in REAL_NDVI:
            observed = date.fromisoformat(day)
            if day in have:
                continue
            session.add(NdviPoint(
                field_id=demo_field.id, observed_on=observed, ndvi=ndvi, evi=evi,
                cloud_pct=cloud, source="sentinel-2-l2a",
            ))
            added += 1
        await session.commit()
        print(f"  + {added} Sentinel-2 NDVI points (demo field)")

        # ---------------------------------------------------- soil samples ---
        soil = (await session.execute(
            select(SoilSample).where(SoilSample.field_id == demo_field.id)
        )).scalar_one_or_none()
        if soil is None:
            session.add(SoilSample(
                field_id=demo_field.id, ph=6.8, ec_ds_m=0.42, organic_carbon_pct=0.54,
                n_ppm=245.0, p_ppm=18.5, k_ppm=168.0, s_ppm=9.2, zn_ppm=0.8, fe_ppm=4.1,
                texture="sandy loam", sampled_at=datetime.now(UTC).replace(tzinfo=None) - timedelta(days=30),
                source="lab",
            ))
            await session.commit()
            print("  + soil sample (demo field)")

    await eng.dispose()
    print("\nseed complete")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true", help="delete existing rows first")
    ap.add_argument("--dsn", default="",
                    help="override the database DSN (e.g. sqlite+aiosqlite:////tmp/dhenu.db)")
    args = ap.parse_args()
    target = args.dsn or str(settings.postgres_dsn)
    print(f"seeding {target}")
    asyncio.run(seed(reset=args.reset, dsn=args.dsn or None))


if __name__ == "__main__":
    main()
