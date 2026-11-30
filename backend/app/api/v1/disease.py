from __future__ import annotations

import asyncio
import os
from datetime import UTC, datetime

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status
from sqlalchemy import select

from app.api.deps import CurrentUser, SessionDep
from app.core.config import settings
from app.core.security import sha256_bytes
from app.ml.inference.disease import ModelNotPromotedError, classifier, severity_for
from app.models.prediction import DiseaseImage, DiseasePrediction
from app.schemas.prediction import DiseasePredictionOut as PredictionOut
from app.services.storage import storage

router = APIRouter(prefix="/disease", tags=["disease"])

# Actionable, crop-stage aware remediation text keyed by disease label.
ADVICE: dict[str, str] = {
    "healthy": "Crop looks healthy. Keep the current spray schedule and continue weekly scouting.",
    "bacterial_blight": "Remove and destroy affected leaves. Apply copper-based bactericide at 3 g/L; avoid overhead irrigation.",
    "early_blight": "Spray Mancozeb 75% WP @ 2.5 g/L or Azoxystrobin 23% SC @ 0.5 mL/L. Repeat after 10-12 days.",
    "late_blight": "Urgent: apply Metalaxyl + Mancozeb @ 2.5 g/L and remove infected tubers. Inform your agri officer.",
    "leaf_mold": "Improve ventilation; spray Difenoconazole 25% EC @ 0.5 mL/L.",
    "septoria_leaf_spot": "Spray Mancozeb @ 2 g/L and remove crop residue after harvest.",
    "spider_mites": "Spray Spiromesifen 22.9% SC @ 1 mL/L; avoid broad-spectrum insecticides.",
    "mosaic_virus": "No chemical control. Rogue infected plants and control the whitefly vector with Imidacloprid 17.8% SL @ 0.3 mL/L.",
    "yellow_leaf_curl_virus": "Control whitefly; use neem oil 1500 ppm @ 3 mL/L. Do not save seed from infected plants.",
    "rust": "Spray Propiconazole 25% EC @ 1 mL/L at the first pustule stage.",
    "powdery_mildew": "Spray wettable sulphur 80% WDG @ 2 g/L or Hexaconazole 5% SC @ 1 mL/L.",
    "black_rot": "Spray Carbendazim 50% WP @ 1 g/L with Mancozeb; remove infected debris.",
    "coral_spot": "Remove infected fruits; spray Carbendazim @ 1 g/L.",
    "esca": "No direct control - prune infected vines and remove them; avoid stress during fruiting.",
    # --- the remaining PlantVillage diseases, keyed by the disease part of
    # the class name ("Apple___Apple_scab" -> "apple_scab") ---
    "apple_scab": "Remove and destroy infected leaves and fallen fruit; spray Mancozeb 75% WP @ 2.5 g/L or Hexaconazole 5% SC @ 1 mL/L at the pink-bud stage.",
    "cedar_apple_rust": "Spray Difenoconazole 25% EC @ 0.5 mL/L from the orange rust-pustule stage; remove infected leaves.",
    "cercospora_leaf_spot_gray_leaf_spot": "Spray Carbendazim 50% WP @ 1 g/L or Azoxystrobin 23% SC @ 0.5 mL/L; rotate the residue after harvest.",
    "common_rust_": "Spray Propiconazole 25% EC @ 1 mL/L at the first pustule stage; remove the alternate host.",
    "northern_leaf_blight": "Spray Mancozeb 75% WP @ 2.5 g/L or Chlorothalonil @ 2 g/L before the lesions coalesce.",
    "leaf_blight_(isariopsis_leaf_spot)": "Spray Mancozeb 75% WP @ 2.5 g/L or Difenoconazole 25% EC @ 0.5 mL/L.",
    "haunglongbing_(citrus_greening)": "No curative control. Rogue infected trees and control the psyllid vector; use disease-free planting material.",
    "bacterial_spot": "Spray Copper Oxychloride 50% WP @ 3 g/L with Streptomycin 90% + Tetracycline 10% @ 0.3 g/L; avoid working the crop when wet.",
    "leaf_scorch": "Remove infected leaves; maintain soil moisture and avoid drought stress, which aggravates leaf scorch.",
    "spider_mites_two-spotted_spider_mite": "Spray Spiromesifen 22.9% SC @ 1 mL/L or Dicofol 17.8% EC @ 1.5 mL/L; avoid broad-spectrum insecticides that flare mites.",
    "target_spot": "Spray Chlorothalonil 75% WP @ 2 g/L or Azoxystrobin 23% SC @ 0.5 mL/L; mulch to reduce soil splash.",
    "tomato_yellow_leaf_curl_virus": "Control whitefly; use neem oil 1500 ppm @ 3 mL/L. Do not save seed from infected plants.",
    "tomato_mosaic_virus": "No chemical control. Rogue infected plants and control the whitefly vector with Imidacloprid 17.8% SL @ 0.3 mL/L.",
    "healthy_leaf": "Crop looks healthy. Keep the current spray schedule and continue weekly scouting.",
}


def advice_for(label: str | None) -> str | None:
    """Look up remediation text for a PlantVillage class name.

    The class names are ``"<crop>___<disease>"`` ("Tomato___Early_blight")
    while the advice table is keyed by the bare disease name, so the lookup
    normalises first. Without this the advice was silently ``None`` for every
    prediction.
    """
    if not label:
        return None
    if label in ADVICE:
        return ADVICE[label]
    disease = label.split("___")[-1].strip().lower()
    return ADVICE.get(disease)


@router.post("/predict", response_model=PredictionOut)
async def predict(
    session: SessionDep,
    user: CurrentUser,
    image: UploadFile = File(...),
    field_id: str | None = Form(default=None),
    lat: float | None = Form(default=None),
    lon: float | None = Form(default=None),
) -> PredictionOut:
    data = await image.read()
    if not data:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Empty image")
    if len(data) > 12 * 1024 * 1024:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "Image exceeds 12 MB")

    digest = sha256_bytes(data)
    cached = await session.scalar(
        select(DiseasePrediction).where(
            DiseasePrediction.image_id.in_(
                select(DiseaseImage.id).where(DiseaseImage.sha256 == digest)
            )
        ).order_by(DiseasePrediction.created_at.desc()).limit(1)
    )
    if cached is not None:
        # A cached row can outlive the object it points at: the local-disk
        # fallback lives on a tmpfs that is wiped on reboot, and a MinIO/S3
        # bucket can have a lifecycle policy. Serving that URL would 404, so
        # the cache is only honoured when the overlay is still there - other-
        # wise the prediction is recomputed and the overlay re-rendered.
        overlay_present = not cached.gradcam_key or storage.exists(cached.gradcam_key)
        if overlay_present:
            # Severity and advice are *derived* from the predicted label, not
            # observations, so they are recomputed on the cached row as well.
            # Returning the stored columns would keep serving the value written
            # by an older build of the severity table.
            cached_out = PredictionOut.model_validate(cached).model_dump()
            cached_out["severity"] = severity_for(cached.label)
            cached_out["advice"] = advice_for(cached.label)
            if cached.gradcam_key:
                cached_out["gradcam_url"] = f"/api/v1/files/{cached.gradcam_key}"
            return PredictionOut(**cached_out)

    # Offload CPU-bound inference to a worker thread so the event loop stays free.
    try:
        result = await asyncio.to_thread(classifier.predict, data)
    except ModelNotPromotedError as exc:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc

    key, _ = storage.build_key(f"disease/{field_id or 'general'}", data)
    storage.put(key, data, content_type=image.content_type or "image/jpeg")

    img = DiseaseImage(
        field_id=field_id,
        farmer_id=user.id,
        storage_key=key,
        sha256=digest,
        captured_at=datetime.now(UTC),
        lat=lat,
        lon=lon,
        device_meta={"content_type": image.content_type, "filename": image.filename},
    )
    session.add(img)
    await session.flush()

    # The Grad-CAM overlay is rendered by the classifier and must be persisted
    # before the row is written, otherwise `gradcam_key` points at an object
    # that was never stored and the returned URL 404s.
    gradcam_key: str | None = None
    if result.gradcam_png:
        stem, _ = os.path.splitext(key)
        gradcam_key = f"{stem}_gradcam.png"
        storage.put(gradcam_key, result.gradcam_png, content_type="image/png")

    pred = DiseasePrediction(
        image_id=img.id,
        field_id=field_id,
        model_name=settings.disease_model_name,
        model_version=result.model_version,
        label=result.label,
        confidence=result.confidence,
        topk=result.topk,
        severity=result.severity,
        gradcam_key=gradcam_key,
        is_abstained=result.is_abstained,
        latency_ms=result.latency_ms,
    )
    session.add(pred)
    await session.flush()

    advice = None
    if not result.is_abstained:
        advice = advice_for(result.label)
        if result.severity in {"critical", "high"}:
            advice = (advice or "") + " Severity is high - please contact your agri officer."

    return PredictionOut(
        id=pred.id,
        image_id=img.id,
        label=result.label,
        confidence=result.confidence,
        topk=result.topk,
        severity=result.severity,
        is_abstained=result.is_abstained,
        latency_ms=result.latency_ms,
        model_version=result.model_version,
        advice=advice,
        gradcam_url=f"/api/v1/files/{pred.gradcam_key}" if pred.gradcam_key else None,
        created_at=pred.created_at,
    )


@router.get("/history")
async def history(session: SessionDep, user: CurrentUser, limit: int = 50) -> list[dict]:
    rows = await session.scalars(
        select(DiseasePrediction)
        .join(DiseaseImage, DiseaseImage.id == DiseasePrediction.image_id)
        .where(DiseaseImage.farmer_id == user.id)
        .order_by(DiseasePrediction.created_at.desc())
        .limit(limit)
    )
    return [
        {
            "id": p.id, "label": p.label, "confidence": p.confidence,
            # Severity is derived from the label, so it is recomputed here
            # rather than read from the stored column (which may predate a
            # fix to the severity table).
            "severity": severity_for(p.label), "abstained": p.is_abstained,
            "created_at": p.created_at, "advice": advice_for(p.label),
        }
        for p in rows
    ]
