#!/usr/bin/env python3
"""Wait for the Open-Meteo quota, then build the real yield dataset.

The free archive API enforces an hourly request limit (we measured HTTP 429
after ~90 single-location requests). The fix is twofold:

  1. Batch locations - the API accepts comma-separated latitude/longitude and
     returns one result per location, so 300 districts fit in 3 requests
     instead of 300.
  2. Poll politely until the quota resets, rather than hammering a 429.

    python scripts/fetch_weather_when_quota_allows.py --max-districts 300
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
PROBE = ("https://archive-api.open-meteo.com/v1/archive?latitude=12.33&longitude=75.95"
         "&start_date=2001-01-01&end_date=2001-06-30&daily=temperature_2m_max&timezone=Asia/Kolkata")


def quota_ready() -> bool:
    try:
        req = Request(PROBE, headers={"User-Agent": "dhenu-research/1.0"})
        with urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        return "daily" in payload
    except Exception as exc:
        if "429" in str(exc):
            return False
        # Any other error (transient) is treated as "not ready".
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-districts", type=int, default=300)
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--out", default="data/yield")
    ap.add_argument("--max-wait-minutes", type=float, default=720.0)
    ap.add_argument("--poll-seconds", type=float, default=120.0,
                    help="Seconds between quota probes. Keep this generous: every "
                         "probe is itself an API request.")
    args = ap.parse_args()

    deadline = time.time() + args.max_wait_minutes * 60
    waited = 0
    last_report = -1
    while not quota_ready():
        if time.time() > deadline:
            print("timed out waiting for the Open-Meteo quota", file=sys.stderr)
            raise SystemExit(2)
        minutes = int(waited // 60)
        if minutes != last_report:
            last_report = minutes
            print(f"waiting for the Open-Meteo quota ... ({minutes} min elapsed)", flush=True)
        time.sleep(args.poll_seconds)
        waited += args.poll_seconds
    print(f"quota available after {waited // 60} min - fetching", flush=True)

    cmd = [
        sys.executable, "-u", str(ROOT / "scripts" / "prepare_yield_data.py"),
        "--out", args.out, "--max-districts", str(args.max_districts),
        "--batch", str(args.batch),
    ]
    rc = subprocess.call(cmd, cwd=str(ROOT))
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
