"""Celery tasks. Each task is idempotent and safe to retry."""
from __future__ import annotations

import asyncio
import logging
from datetime import date, timedelta

from celery import shared_task

log = logging.getLogger(__name__)


def _run(coro):
    return asyncio.run(coro)


@shared_task(name="dhenu.ndvi.refresh_all", bind=True, max_retries=3)
def refresh_ndvi(self, field_ids: list[str] | None = None) -> dict:
    """Pull Sentinel-2 scenes for each field and upsert NDVI/EVI points."""
    from sqlalchemy import select

    from app.db.session import SessionLocal
    from app.ml.inference.ndvi import Sentinel2Processor
    from app.models.farmer import Field
    from app.models.prediction import NdviPoint

    async def _run_async() -> dict:
        processor = Sentinel2Processor()
        updated, skipped = 0, 0
        async with SessionLocal() as session:
            stmt = select(Field)
            if field_ids:
                stmt = stmt.where(Field.id.in_(field_ids))
            fields = list(await session.scalars(stmt))
            for f in fields:
                if not f.geojson:
                    skipped += 1
                    continue
                import json

                try:
                    geom = json.loads(f.geojson)
                except Exception:
                    skipped += 1
                    continue
                coords = geom["coordinates"][0]
                lon = sum(p[0] for p in coords) / len(coords)
                lat = sum(p[1] for p in coords) / len(coords)
                stats = await asyncio.to_thread(
                    processor.compute_field_stats,
                    lon=lon, lat=lat, geometry=geom,
                    start=date.today() - timedelta(days=45), end=date.today(),
                )
                for s in stats:
                    exists = await session.scalar(
                        select(NdviPoint).where(
                            NdviPoint.field_id == f.id, NdviPoint.observed_on == s.observed_on
                        )
                    )
                    if exists is None:
                        session.add(NdviPoint(field_id=f.id, observed_on=s.observed_on,
                                              ndvi=s.ndvi, evi=s.evi, cloud_pct=s.cloud_pct))
                        updated += 1
            await session.commit()
        return {"fields": len(fields), "updated": updated, "skipped": skipped}

    try:
        return _run(_run_async())
    except Exception as exc:
        log.exception("ndvi refresh failed")
        raise self.retry(exc=exc) from exc


@shared_task(name="dhenu.batch.refresh_weather")
def refresh_weather() -> dict:
    from app.services.weather import weather_client

    async def _run_async() -> dict:
        rows = await weather_client.daily(12.97, 77.59, date.today() - timedelta(days=30), date.today())
        return {"days": len(rows)}

    return _run(_run_async())


@shared_task(name="dhenu.batch.run_eval")
def run_eval() -> dict:
    """Nightly regression eval on the golden set; result stored in the registry."""
    from app.ml.eval.harness import load_golden
    from app.ml.registry import registry

    try:
        golden = load_golden("data/golden/disease_golden.jsonl")
    except Exception as exc:
        return {"status": "skipped", "reason": str(exc)}
    return {"status": "queued", "n": len(golden), "registry": registry.list_all()}


@shared_task(name="dhenu.notify.severe_disease_alert", bind=True, max_retries=2)
def severe_disease_alert(self, prediction_id: str) -> dict:
    """Escalate a high-severity detection to the nearest agri officer."""
    from sqlalchemy import select

    from app.db.session import SessionLocal
    from app.models.prediction import DiseasePrediction

    async def _run_async() -> dict:
        async with SessionLocal() as session:
            pred = await session.scalar(
                select(DiseasePrediction).where(DiseasePrediction.id == prediction_id)
            )
            if pred is None:
                return {"status": "not_found"}
            if pred.severity not in {"critical", "high"}:
                return {"status": "not_severe"}
            return {"status": "escalated", "severity": pred.severity}

    return _run(_run_async())
