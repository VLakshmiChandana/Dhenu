"""Open-Meteo agro-meteorology client (free, no API key required)."""
from __future__ import annotations

import logging
from datetime import date, timedelta
from typing import Any

import httpx

from app.core.config import settings

log = logging.getLogger(__name__)

AGRO_VARS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "precipitation_sum",
    "relative_humidity_2m_mean",
    "shortwave_radiation_sum",
    "wind_speed_10m_max",
    "et0_fao_evapotranspiration",
]


class WeatherClient:
    async def _fetch(self, url: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        """Fetch a daily block from one of the Open-Meteo endpoints."""
        try:
            async with httpx.AsyncClient(timeout=25.0) as client:
                r = await client.get(url, params=params)
                r.raise_for_status()
                payload = r.json()
        except Exception as exc:
            log.warning("open-meteo %s failed: %s", url.rsplit("/", 2)[-2], exc)
            return []
        daily = payload.get("daily", {})
        times: list[str] = daily.get("time", [])
        rows: list[dict[str, Any]] = []
        for i, t in enumerate(times):
            row: dict[str, Any] = {"date": t}
            for key in AGRO_VARS:
                vals = daily.get(key) or []
                row[key] = vals[i] if i < len(vals) else None
            rows.append(row)
        return rows

    async def daily(
        self, lat: float, lon: float, start: date, end: date
    ) -> list[dict[str, Any]]:
        """Daily agro-meteorology for a date range.

        Open-Meteo splits its data across two endpoints: the *forecast* API
        serves roughly the last 92 days, while the *archive* API serves ERA5
        for anything older. A completed cropping season therefore 400s on the
        forecast endpoint - which silently produced forecasts with no weather
        features at all. The range is split at the forecast window and the two
        halves are stitched together.
        """
        if end < start:
            return []
        today = date.today()
        window_start = today - timedelta(days=settings.open_meteo_forecast_window_days)

        def params(a: date, b: date) -> dict[str, Any]:
            return {
                "latitude": lat,
                "longitude": lon,
                "start_date": a.isoformat(),
                "end_date": b.isoformat(),
                "daily": ",".join(AGRO_VARS),
                "timezone": "auto",
            }

        rows: list[dict[str, Any]] = []
        if start < window_start:
            archive_end = min(end, window_start - timedelta(days=1))
            rows.extend(await self._fetch(settings.open_meteo_archive_url, params(start, archive_end)))
        recent_start = max(start, window_start)
        if recent_start <= end:
            rows.extend(await self._fetch(settings.open_meteo_url, params(recent_start, end)))

        if not rows:
            return []
        # Deduplicate on date, archive first (it is the authoritative source
        # for historical days), and keep the series ordered.
        merged: dict[str, dict[str, Any]] = {}
        for row in rows:
            merged.setdefault(row["date"], row)
        return [merged[k] for k in sorted(merged)]

    async def current(self, lat: float, lon: float) -> dict[str, Any]:
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                r = await client.get(
                    settings.open_meteo_url,
                    params={
                        "latitude": lat, "longitude": lon,
                        "current": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m",
                        "timezone": "auto",
                    },
                )
                r.raise_for_status()
                return r.json().get("current", {})
        except Exception as exc:
            log.warning("open-meteo current failed: %s", exc)
            return {}


weather_client = WeatherClient()
