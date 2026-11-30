"""Seed demo data: users (farmer / officer / admin), fields, soil samples, schemes.

    python scripts/seed_demo.py

Idempotent - safe to run repeatedly.
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.core.security import hash_password
from app.db.session import SessionLocal, init_models
from app.models.farmer import Farmer, Field, SoilSample
from app.models.scheme import Scheme
from app.models.user import User, UserRole
from sqlalchemy import select

# A small plot around Mandya, Karnataka (groundnut / ragi belt)
PLOT = {
    "type": "Polygon",
    "coordinates": [[
        [76.6900, 12.5200], [76.6950, 12.5200], [76.6950, 12.5245],
        [76.6900, 12.5245], [76.6900, 12.5200],
    ]],
}

SCHEMES = [
    {
        "code": "PM-KISAN",
        "name": "PM Kisan Samman Nidhi",
        "level": "central",
        "category": "income_support",
        "summary": "Rs 6,000 per year in three equal instalments to landholding farmer families.",
        "benefit": "Rs 2,000 x 3 instalments per year",
        "eligibility_rules": {"all": [
            {"field": "land_area_ha", "op": ">", "value": 0.0},
            {"field": "land_area_ha", "op": "<=", "value": 2.0},
        ]},
        "apply_url": "https://pmkisan.gov.in",
    },
    {
        "code": "PMFBY",
        "name": "Pradhan Mantri Fasal Bima Yojana",
        "level": "central",
        "category": "insurance",
        "summary": "Crop insurance covering yield loss from natural calamities, pests and disease.",
        "benefit": "Farmer pays 2% of the sum insured for kharif, 1.5% for rabi",
        "eligibility_rules": {"all": [
            {"field": "land_area_ha", "op": ">", "value": 0.0},
        ]},
        "apply_url": "https://pmfby.gov.in",
    },
    {
        "code": "KCC",
        "name": "Kisan Credit Card",
        "level": "central",
        "category": "credit",
        "summary": "Short-term credit for crop production, allied activities and household needs.",
        "benefit": "Interest subvention and collateral-free limit up to Rs 2 lakh",
        "eligibility_rules": {"all": [
            {"field": "has_bank_account", "op": "==", "value": True},
        ]},
        "apply_url": "https://www.myscheme.gov.in/schemes/kcc",
    },
    {
        "code": "KARNATAKA-MULITIE",
        "name": "Karnataka Multi-Tasking Agricultural Worker Scheme",
        "level": "state",
        "state": "Karnataka",
        "category": "welfare",
        "summary": "Support for agricultural labour households through social security and housing.",
        "benefit": "Annual assistance and pension linkage",
        "eligibility_rules": {"all": [
            {"field": "state", "op": "in", "value": ["Karnataka"]},
        ]},
        "apply_url": "https://grama Karnataka.gov.in",
    },
]


async def main() -> None:
    await init_models()
    async with SessionLocal() as session:
        # ---- users ----
        users = [
            ("farmer@dhenu.dev", "Farmer", UserRole.FARMER, "farmer1234"),
            ("officer@dhenu.dev", "KVK Officer", UserRole.AGRO_OFFICER, "officer1234"),
            ("admin@dhenu.dev", "Admin", UserRole.ADMIN, "admin12345"),
        ]
        made_users = []
        for email, name, role, password in users:
            existing = await session.scalar(select(User).where(User.email == email))
            if existing:
                made_users.append(existing)
                continue
            u = User(email=email, full_name=name, password_hash=hash_password(password),
                     role=role, phone=f"+919{random_suffix()}")
            session.add(u)
            await session.flush()
            made_users.append(u)
            print(f"  + user {email} / {password}")

        # ---- farmer + fields ----
        farmer_user = made_users[0]
        farmer = await session.scalar(select(Farmer).where(Farmer.user_id == farmer_user.id))
        if farmer is None:
            farmer = Farmer(
                user_id=farmer_user.id, full_name="Ravi Kumar", phone="+919812345678",
                village="Mandya", district="Mandya", state="Karnataka",
                pincode="571401", land_area_ha=1.8, primary_crops="groundnut,ragi",
                language="kn",
            )
            session.add(farmer)
            await session.flush()
            print("  + farmer profile (1.8 ha, Mandya, Karnataka)")

        if not farmer.fields:
            f1 = Field(farmer_id=farmer.id, name="North plot", area_ha=1.0, crop="groundnut",
                       variety="KCG-2", soil_type="red sandy", irrigation_type="rainfed",
                       geojson=json.dumps(PLOT))
            f2 = Field(farmer_id=farmer.id, name="Canal field", area_ha=0.8, crop="ragi",
                       variety="Indira-1", soil_type="black", irrigation_type="canal",
                       geojson=json.dumps(PLOT))
            session.add_all([f1, f2])
            await session.flush()
            session.add_all([
                SoilSample(field_id=f1.id, ph=6.4, ec_ds_m=0.32, organic_carbon_pct=0.58,
                           n_ppm=245, p_ppm=18, k_ppm=142, s_ppm=12, source="lab"),
                SoilSample(field_id=f2.id, ph=7.1, ec_ds_m=0.21, organic_carbon_pct=0.71,
                           n_ppm=310, p_ppm=24, k_ppm=198, s_ppm=18, source="lab"),
            ])
            print("  + 2 fields + soil samples")

        # ---- schemes ----
        for s in SCHEMES:
            existing = await session.scalar(select(Scheme).where(Scheme.code == s["code"]))
            if existing:
                continue
            session.add(Scheme(**s))
            print(f"  + scheme {s['code']}")

        await session.commit()

    print("\nDemo accounts:")
    print("  farmer@dhenu.dev  / farmer1234")
    print("  officer@dhenu.dev / officer1234")
    print("  admin@dhenu.dev   / admin12345")


def random_suffix() -> str:
    import secrets
    return secrets.randbelow(10 ** 8).__str__().zfill(8)


if __name__ == "__main__":
    asyncio.run(main())
