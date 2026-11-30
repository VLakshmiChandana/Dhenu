#!/usr/bin/env python3
"""Produce a real Sentinel-2 NDVI/EVI series for a field.

    python scripts/prepare_ndvi.py --lon 75.94842 --lat 12.33301 \
        --start 2026-07-01 --end 2026-10-31 --out data/real_ndvi_series.json

This is the *offline* driver for the same code the Celery beat job runs
(`app.ml.inference.ndvi.Sentinel2Processor`), so the numbers in the report
can be regenerated from a command rather than copied from a notebook.

What it actually does, per scene:

  1. Convert lon/lat to an MGRS tile with the `mgrs` package (hand-rolled
     lat-band maths is wrong - this was measured).
  2. List the real objects under
     `sentinel-s2-l2a/tiles/<zone>/<band>/<sq>/<YYYY>/<M>/<D>/<granule>/<res>/`
     with a real S3 ListObjectsV2 request.
  3. Pick the granule with the fewest cloud pixels (from the SCL band).
  4. Read the JP2 windows directly with rasterio over `/vsicurl` (HTTP range
     requests - no 700 MB download).
  5. Reproject to the field's UTM zone with pyproj, resample SCL to the band
     grid with a manual inverse-affine, and drop the cloud classes
     {0, 1, 2, 3, 6, 8, 9, 10}.
  6. Compute NDVI = (NIR - Red) / (NIR + Red) and
     EVI = 2.5 (NIR - Red) / (NIR + 6 Red - 7.5 Blue + 1), with L2A
     reflectance divided by 10000.

Every month in the window is scanned - an early-exit once stopped the series
at July.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lon", type=float, default=75.94842)
    ap.add_argument("--lat", type=float, default=12.33301)
    ap.add_argument("--start", default="2026-07-01")
    ap.add_argument("--end", default="2026-10-31")
    ap.add_argument("--radius-deg", type=float, default=0.0025,
                    help="half-width of the sampled window (~250 m)")
    ap.add_argument("--max-scenes", type=int, default=12)
    ap.add_argument("--out", default="data/real_ndvi_series.json")
    args = ap.parse_args()

    from app.ml.inference.ndvi import Sentinel2Processor

    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end)

    processor = Sentinel2Processor()
    stats = processor.compute_field_stats(
        lon=args.lon,
        lat=args.lat,
        start=start,
        end=end,
        max_scenes=args.max_scenes,
    )

    if not stats:
        print("no usable Sentinel-2 scenes found in the window", file=sys.stderr)
        raise SystemExit(1)

    series = []
    for s in stats:
        series.append({
            "date": s.observed_on.isoformat(),
            "ndvi": round(float(s.ndvi), 4),
            "evi": round(float(s.evi), 4) if s.evi is not None else None,
            "cloud_pct": round(float(s.cloud_pct), 2) if s.cloud_pct is not None else None,
            "valid_pixels": int(s.valid_pixels) if s.valid_pixels is not None else None,
            "source": "sentinel-2-l2a",
            "scene": s.scene,
            "tile": s.band_tile,
        })

    ndvis = [r["ndvi"] for r in series]
    evis = [r["evi"] for r in series if r["evi"] is not None]
    payload = {
        "field": {"lon": args.lon, "lat": args.lat},
        "window": {"start": args.start, "end": args.end},
        "n_observations": len(series),
        "ndvi": {"min": min(ndvis), "max": max(ndvis), "mean": round(sum(ndvis) / len(ndvis), 4)},
        "evi": ({"min": min(evis), "max": max(evis), "mean": round(sum(evis) / len(evis), 4)}
                if evis else None),
        "series": series,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))

    print(f"{len(series)} observations")
    print(f"  NDVI  min={payload['ndvi']['min']:.4f}  max={payload['ndvi']['max']:.4f}  "
          f"mean={payload['ndvi']['mean']:.4f}")
    if payload["evi"]:
        print(f"  EVI   min={payload['evi']['min']:.4f}  max={payload['evi']['max']:.4f}  "
              f"mean={payload['evi']['mean']:.4f}")
    print(f"  -> {out}")


if __name__ == "__main__":
    main()
