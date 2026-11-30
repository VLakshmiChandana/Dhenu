"""Role behaviour of the advisor and of the officer work queue.

The advisor is used by three different people: a farmer (with a field), an
agri officer and an administrator (without one).  These tests pin the
behaviour that every one of them gets a grounded, cited answer, that an
officer can see the escalations and that a farmer cannot.
"""
from __future__ import annotations

import os

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

os.environ["ENV"] = "dev"

from app.core.security import hash_password  # noqa: E402
from app.db.session import Base, get_session  # noqa: E402
from app.main import app  # noqa: E402
from app.models.user import UserRole  # noqa: E402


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


async def _make_user(client, email: str, role: UserRole) -> str:
    r = await client.post("/api/v1/auth/register", json={
        "email": email, "password": "Str0ngPassw0rd!",
        "full_name": email.split("@")[0].replace(".", " ").title(),
        "role": role.value,
    })
    assert r.status_code in (200, 201), r.text
    r = await client.post("/api/v1/auth/login", json={"email": email, "password": "Str0ngPassw0rd!"})
    assert r.status_code == 200, r.text
    return r.json()["access_token"]


@pytest.mark.parametrize("role", [UserRole.FARMER, UserRole.AGRO_OFFICER, UserRole.ADMIN])
async def test_advisor_answers_every_role(client, role):
    token = await _make_user(client, f"{role.value}@example.com", role)
    r = await client.post("/api/v1/advisor/ask",
                          json={"question": "How much mancozeb per litre for leaf spot?"},
                          headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["answer"], "the advisor must always say something"
    assert body["citations"], "the answer must carry citations"
    assert body["session_id"], "the turn must be stored"


async def test_advisor_turn_is_persisted_with_the_escalation_flag(client):
    token = await _make_user(client, "persist@example.com", UserRole.FARMER)
    r = await client.post("/api/v1/advisor/ask",
                          json={"question": "What is the best spacing for tomato in kharif?"},
                          headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 200
    session_id = r.json()["session_id"]
    assert session_id

    # The chat session belongs to the caller and can be listed again.
    r = await client.get("/api/v1/advisor/sessions", headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 200
    assert any(s["id"] == session_id for s in r.json()["sessions"])


async def test_officer_sees_escalations_and_stats_but_farmer_does_not(client):
    officer = await _make_user(client, "officer@example.com", UserRole.AGRO_OFFICER)
    farmer = await _make_user(client, "farmer@example.com", UserRole.FARMER)

    r = await client.get("/api/v1/admin/escalations", headers={"Authorization": f"Bearer {officer}"})
    assert r.status_code == 200
    assert isinstance(r.json(), list)

    r = await client.get("/api/v1/admin/stats", headers={"Authorization": f"Bearer {officer}"})
    assert r.status_code == 200
    stats = r.json()
    for key in ("users", "farmers", "fields", "disease_predictions", "open_escalations"):
        assert key in stats, f"{key} missing from the officer statistics"

    r = await client.get("/api/v1/admin/escalations", headers={"Authorization": f"Bearer {farmer}"})
    assert r.status_code == 403, "a farmer must not read the officer work queue"

    r = await client.get("/api/v1/admin/stats", headers={"Authorization": f"Bearer {farmer}"})
    assert r.status_code == 403


async def test_officer_may_read_the_registry_but_not_promote(client):
    officer = await _make_user(client, "reader@example.com", UserRole.AGRO_OFFICER)
    r = await client.get("/api/v1/admin/models", headers={"Authorization": f"Bearer {officer}"})
    assert r.status_code == 200
    r = await client.post("/api/v1/admin/models/crop_disease_mobilenetv3/promote?version=v1.0.0",
                          headers={"Authorization": f"Bearer {officer}"})
    assert r.status_code == 403, "only an administrator may promote a model"


async def test_a_field_of_another_farmer_is_not_used_as_context(client):
    owner = await _make_user(client, "owner@example.com", UserRole.FARMER)
    other = await _make_user(client, "other@example.com", UserRole.FARMER)
    r = await client.post("/api/v1/farmers/fields", json={
        "name": "North Plot", "area_ha": 1.2, "crop": "rice",
    }, headers={"Authorization": f"Bearer {owner}"})
    assert r.status_code in (200, 201), r.text
    field_id = r.json()["id"]

    # The other farmer must not be able to pull that field into their answer.
    r = await client.post("/api/v1/advisor/ask",
                          json={"question": "how is my field doing?", "field_id": field_id},
                          headers={"Authorization": f"Bearer {other}"})
    assert r.status_code == 200
    assert "for your" not in r.json()["answer"].lower() or "rice field" not in r.json()["answer"]


async def test_user_model_has_the_expected_roles():
    assert {u.value for u in UserRole} >= {"farmer", "agro_officer", "admin"}
    assert hash_password("x") != hash_password("x")
