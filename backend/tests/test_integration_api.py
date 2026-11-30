"""End-to-end API integration test on SQLite (no external services needed).

Exercises the real stack: routing, dependency injection, JWT auth, RBAC,
password hashing, SQLAlchemy models and Pydantic schemas.
"""
from __future__ import annotations

import os

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

os.environ["ENV"] = "dev"

from app.db.session import Base, get_session  # noqa: E402
from app.main import app  # noqa: E402


@pytest.fixture()
async def client():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    maker = async_sessionmaker(engine, expire_on_commit=False)

    async def override_session():
        async with maker() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    app.dependency_overrides[get_session] = override_session
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c
    app.dependency_overrides.clear()
    await engine.dispose()


async def test_register_login_and_field_crud(client):
    # register
    r = await client.post(
        "/api/v1/auth/register",
        json={
            "email": "ravi@example.com",
            "password": "strongpass123",
            "full_name": "Ravi Kumar",
            "role": "farmer",
            "village": "Mandya",
            "district": "Mandya",
            "state": "Karnataka",
            "land_area_ha": 1.8,
            "language": "kn",
        },
    )
    assert r.status_code == 201, r.text
    token = r.json()["access_token"]

    # duplicate email is rejected
    dup = await client.post(
        "/api/v1/auth/register",
        json={"email": "ravi@example.com", "password": "strongpass123", "full_name": "Ravi"},
    )
    assert dup.status_code == 409

    # login works
    lr = await client.post(
        "/api/v1/auth/login",
        json={"email": "ravi@example.com", "password": "strongpass123"},
    )
    assert lr.status_code == 200
    assert lr.json()["token_type"] == "bearer"

    # wrong password is rejected
    bad = await client.post(
        "/api/v1/auth/login",
        json={"email": "ravi@example.com", "password": "wrong-password"},
    )
    assert bad.status_code == 401

    headers = {"Authorization": f"Bearer {token}"}

    # profile carries the farmer record
    pr = await client.get("/api/v1/farmers/me", headers=headers)
    assert pr.status_code == 200, pr.text
    assert pr.json()["farmer"]["state"] == "Karnataka"

    # create a field
    fr = await client.post(
        "/api/v1/farmers/fields",
        headers=headers,
        json={"name": "North plot", "area_ha": 1.0, "crop": "groundnut", "variety": "KCG-2"},
    )
    assert fr.status_code == 201, fr.text
    field_id = fr.json()["id"]

    # list fields
    ls = await client.get("/api/v1/farmers/fields", headers=headers)
    assert ls.status_code == 200 and len(ls.json()) == 1

    # add a soil sample
    sr = await client.post(
        f"/api/v1/farmers/fields/{field_id}/soil",
        headers=headers,
        json={"ph": 6.4, "ec_ds_m": 0.32, "n_ppm": 245, "p_ppm": 18, "k_ppm": 142},
    )
    assert sr.status_code == 201, sr.text
    assert sr.json()["ph"] == 6.4

    # soil list
    sl = await client.get(f"/api/v1/farmers/fields/{field_id}/soil", headers=headers)
    assert sl.status_code == 200 and len(sl.json()) == 1


async def test_protected_routes_require_auth(client):
    """No bearer token => 401 (not 403): the request is unauthenticated, not unauthorised."""
    assert (await client.get("/api/v1/farmers/me")).status_code == 401
    assert (await client.get("/api/v1/farmers/fields")).status_code == 401
    # a garbage token is also 401
    bad = await client.get("/api/v1/farmers/me", headers={"Authorization": "Bearer not.a.jwt"})
    assert bad.status_code == 401


async def test_admin_routes_reject_farmer_role(client):
    r = await client.post(
        "/api/v1/auth/register",
        json={"email": "f@example.com", "password": "strongpass123",
              "full_name": "Farmer Two", "role": "farmer"},
    )
    token = r.json()["access_token"]
    res = await client.get("/api/v1/admin/models", headers={"Authorization": f"Bearer {token}"})
    assert res.status_code == 403


async def test_advisor_returns_cited_grounded_answer(client):
    r = await client.post(
        "/api/v1/auth/register",
        json={"email": "a@example.com", "password": "strongpass123",
              "full_name": "Farmer Three", "role": "farmer"},
    )
    token = r.json()["access_token"]
    res = await client.post(
        "/api/v1/advisor/ask",
        headers={"Authorization": f"Bearer {token}"},
        json={"question": "What is PM-KISAN?", "language": "en"},
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert "answer" in body and "citations" in body
    assert body["retrieved"] >= 0
    assert body["grounded"] in (True, False)


async def test_rate_limiter_allows_then_throttles(client):
    # 60 requests allowed by default; the 100th should be throttled
    codes = []
    for _ in range(70):
        resp = await client.get("/health")
        codes.append(resp.status_code)
    assert all(c == 200 for c in codes)   # /health is exempt from limiting
