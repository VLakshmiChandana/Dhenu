"""Grad-CAM regression tests.

Two failure modes are locked down here:

1. The heatmap itself degenerating to an all-zero map.  That happens silently
   and produces an overlay that looks like a slightly tinted copy of the input,
   so it needs an explicit numeric assertion rather than a smoke check.
2. The rendered overlay never being written to object storage.  The API used to
   record a ``gradcam_key`` on the prediction row but never uploaded the PNG,
   so every ``gradcam_url`` the API handed out 404'd.

The API tests neutralise ``abstain_threshold`` because a synthetic image is
correctly *abstained* on by the model (confidence ~0.38 < 0.55), and the API
deliberately renders no overlay for an abstained prediction.  The point of these
tests is the storage/serving path, not the classifier's confidence.
"""
from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.core.config import settings
from app.db.session import Base, get_session
from app.main import app
from app.ml.inference.disease import classifier
from app.services.storage import LOCAL_ROOT, storage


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
    from httpx import ASGITransport, AsyncClient

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c
    app.dependency_overrides.clear()
    await engine.dispose()


def _leaf_bytes(size: int = 256) -> bytes:
    """A synthetic 'leaf' so the test needs no dataset files."""
    rng = np.random.default_rng(7)
    arr = rng.integers(60, 200, size=(size, size, 3), dtype=np.uint8)
    arr[size // 4 : 3 * size // 4, size // 4 : 3 * size // 4] = (180, 60, 40)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG")
    return buf.getvalue()


def test_gradcam_heatmap_is_not_degenerate():
    """The CAM for the predicted class must carry signal, not be all zeros."""
    import torch

    data = _leaf_bytes()
    classifier._ensure_loaded()
    assert classifier._gradcam is not None, "no Grad-CAM attached to the classifier"

    tensor = classifier._preprocess(data)
    with torch.no_grad():
        logits = classifier._model(tensor)
    class_idx = int(logits.argmax(dim=1).item())

    cam = classifier._gradcam(tensor, class_idx=class_idx)
    assert cam.shape == (1, 224, 224)
    assert float(cam.max()) > 0.5, "Grad-CAM map is degenerate (all zeros)"
    assert float(cam.mean()) > 0.01, "Grad-CAM map carries no signal"
    assert float(cam.min()) >= 0.0, "Grad-CAM map must be non-negative (post-ReLU)"


async def test_gradcam_overlay_is_persisted_and_served(client, monkeypatch):
    """The returned ``gradcam_url`` must resolve to a real PNG."""
    monkeypatch.setattr(settings, "abstain_threshold", 0.0)

    reg = await client.post(
        "/api/v1/auth/register",
        json={
            "email": "gradcam@example.com",
            "password": "strongpass123",
            "full_name": "Grad Cam Tester",
        },
    )
    assert reg.status_code == 201, reg.text
    token = reg.json()["access_token"]

    r = await client.post(
        "/api/v1/disease/predict",
        headers={"Authorization": f"Bearer {token}"},
        files={"image": ("leaf.jpg", _leaf_bytes(), "image/jpeg")},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    gc_url = body.get("gradcam_url")
    assert gc_url, "no gradcam_url returned for a confident prediction"

    # The overlay must be retrievable from storage (this used to 404).
    g = await client.get(gc_url)
    assert g.status_code == 200, f"gradcam overlay not stored: {g.status_code}"
    assert g.headers["content-type"].startswith("image/png")
    assert len(g.content) > 1024
    im = Image.open(io.BytesIO(g.content))
    assert im.format == "PNG"
    assert im.size[0] > 0

    # And the object really is in the storage backend.
    key = gc_url.split("/api/v1/files/", 1)[1]
    assert storage.get(key) is not None
    assert (LOCAL_ROOT / key).exists() or storage._client is not None


async def test_gradcam_url_is_stable_on_cache_hit(client, monkeypatch):
    """A repeat prediction of the same image must still expose the overlay."""
    monkeypatch.setattr(settings, "abstain_threshold", 0.0)

    reg = await client.post(
        "/api/v1/auth/register",
        json={
            "email": "gradcam2@example.com",
            "password": "strongpass123",
            "full_name": "Grad Cam Tester Two",
        },
    )
    token = reg.json()["access_token"]
    payload = _leaf_bytes()

    first = await client.post(
        "/api/v1/disease/predict",
        headers={"Authorization": f"Bearer {token}"},
        files={"image": ("leaf.jpg", payload, "image/jpeg")},
    )
    second = await client.post(
        "/api/v1/disease/predict",
        headers={"Authorization": f"Bearer {token}"},
        files={"image": ("leaf.jpg", payload, "image/jpeg")},
    )
    assert first.status_code == 200 and second.status_code == 200
    assert second.json()["gradcam_url"] == first.json()["gradcam_url"]
    g = await client.get(second.json()["gradcam_url"])
    assert g.status_code == 200


async def test_abstained_prediction_has_no_overlay(client, monkeypatch):
    """Abstention still suppresses the overlay - the guard must not be bypassed."""
    monkeypatch.setattr(settings, "abstain_threshold", 0.999)

    reg = await client.post(
        "/api/v1/auth/register",
        json={
            "email": "gradcam3@example.com",
            "password": "strongpass123",
            "full_name": "Grad Cam Tester Three",
        },
    )
    token = reg.json()["access_token"]
    r = await client.post(
        "/api/v1/disease/predict",
        headers={"Authorization": f"Bearer {token}"},
        files={"image": ("leaf.jpg", _leaf_bytes(), "image/jpeg")},
    )
    assert r.status_code == 200, r.text
    assert r.json()["is_abstained"] is True
    assert r.json()["gradcam_url"] is None


async def test_cached_prediction_re_renders_a_deleted_overlay(client, monkeypatch):
    """A cache row that outlives its object must not serve a dead URL.

    The local-disk fallback lives on a tmpfs that is wiped on reboot, and a
    MinIO/S3 bucket can have a lifecycle policy.  When the overlay behind a
    cached prediction is gone, the API has to notice and re-render it -
    otherwise the user gets a ``gradcam_url`` that 404s.
    """
    monkeypatch.setattr(settings, "abstain_threshold", 0.0)
    if storage._client is not None:  # pragma: no cover - object store in use
        pytest.skip("the local-disk fallback is not active")

    reg = await client.post(
        "/api/v1/auth/register",
        json={
            "email": "gradcam4@example.com",
            "password": "strongpass123",
            "full_name": "Grad Cam Tester Four",
        },
    )
    token = reg.json()["access_token"]
    payload = _leaf_bytes()

    first = await client.post(
        "/api/v1/disease/predict",
        headers={"Authorization": f"Bearer {token}"},
        files={"image": ("leaf.jpg", payload, "image/jpeg")},
    )
    assert first.status_code == 200, first.text
    gc_url = first.json()["gradcam_url"]
    assert gc_url

    key = gc_url.split("/api/v1/files/", 1)[1]
    overlay = LOCAL_ROOT / key
    assert overlay.exists()
    overlay.unlink()
    assert not overlay.exists()

    second = await client.post(
        "/api/v1/disease/predict",
        headers={"Authorization": f"Bearer {token}"},
        files={"image": ("leaf.jpg", payload, "image/jpeg")},
    )
    assert second.status_code == 200, second.text
    new_url = second.json()["gradcam_url"]
    assert new_url, "the API served a prediction with no overlay after the object vanished"

    g = await client.get(new_url)
    assert g.status_code == 200, f"re-rendered overlay is still not served: {g.status_code}"
    assert g.headers["content-type"].startswith("image/png")
    assert len(g.content) > 1024
    assert (LOCAL_ROOT / new_url.split("/api/v1/files/", 1)[1]).exists()
