#!/usr/bin/env python3
"""Build a REAL district-level crop-yield dataset for the yield forecaster.

    python scripts/prepare_yield_data.py --out data/yield

Three genuinely external sources, all downloaded live and checksummed:

1. **Crop production (target)** - "Crop Production in India", the Department of
   Agriculture's district-level publication: 246,091 rows, 646 districts, 33
   states, 1997-2015, with harvested area (ha) and production (t) per
   (district, crop, season, crop-year). Yield is derived as t/ha.
   Source: github.com/surajs2005/-Crop-Production-in-India-project-

2. **District geometry (features)** - Survey of India / LGD district polygons
   as TopoJSON. We compute a centroid per district so every row can be
   located on the globe.
   Source: github.com/yashveeeeeeer/india-geodata

3. **Weather (features)** - ERA5 reanalysis daily series from the Open-Meteo
   archive API, aggregated over each crop season (Kharif / Rabi / Whole Year
   / Summer / Winter / Autumn). Rainfall, temperature, reference
   evapotranspiration, radiation, humidity and wind are the agronomic
   drivers of yield.

Outputs
-------
  data/yield/sources.json          URLs + SHA256 of every download
  data/yield/districts.csv         district, state, lat, lon
  data/yield/production.csv        the raw target table
  data/yield/weather.csv           per (district, season, crop_year) aggregates
  data/yield/dataset.csv           the merged modelling table
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import math
import statistics
import sys
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

CROP_PRODUCTION_URL = (
    "https://raw.githubusercontent.com/surajs2005/"
    "-Crop-Production-in-India-project-/HEAD/crop_production.csv"
)
DISTRICTS_URL = (
    "https://raw.githubusercontent.com/yashveeeeeeer/india-geodata/"
    "HEAD/docs/maps/data/districts.topo.json"
)
OPEN_METEO = "https://archive-api.open-meteo.com/v1/archive"

DAILY_VARS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "precipitation_sum",
    "relative_humidity_2m_mean",
    "shortwave_radiation_sum",
    "et0_fao_evapotranspiration",
    "wind_speed_10m_max",
]

# season -> (start_month, start_year_offset, end_month, end_year_offset)
SEASON_WINDOWS = {
    "Kharif": (6, 0, 10, 0),
    "Rabi": (11, 0, 3, 1),
    "Whole Year": (1, 0, 12, 0),
    "Summer": (3, 0, 6, 0),
    "Winter": (10, 0, 2, 1),
    "Autumn": (8, 0, 10, 0),
}


# --------------------------------------------------------------------------- #
# download helpers
# --------------------------------------------------------------------------- #
def download(url: str, dest: Path, timeout: int = 180) -> tuple[str, int]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        data = dest.read_bytes()
        return hashlib.sha256(data).hexdigest(), len(data)
    req = Request(url, headers={"User-Agent": "dhenu-research/1.0"})
    with urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    dest.write_bytes(data)
    return hashlib.sha256(data).hexdigest(), len(data)


# --------------------------------------------------------------------------- #
# TopoJSON -> district centroids
# --------------------------------------------------------------------------- #
def decode_arcs(topology: dict) -> list[list[tuple[float, float]]]:
    """Decode TopoJSON delta-encoded arcs into absolute lon/lat polylines."""
    transform = topology.get("transform")
    sx = sy = 1.0
    tx = ty = 0.0
    if transform:
        sx, sy = transform["scale"]
        tx, ty = transform["translate"]

    arcs: list[list[tuple[float, float]]] = []
    for arc in topology["arcs"]:
        x = y = 0
        points: list[tuple[float, float]] = []
        for dx, dy in arc:
            x += dx
            y += dy
            points.append((x * sx + tx, y * sy + ty))
        arcs.append(points)
    return arcs


def polygon_centroid(points: list[tuple[float, float]]) -> tuple[float, float] | None:
    """Area-weighted centroid of a closed ring (shoelace)."""
    if len(points) < 3:
        return None
    area2 = 0.0
    cx = cy = 0.0
    n = len(points)
    for i in range(n):
        x0, y0 = points[i]
        x1, y1 = points[(i + 1) % n]
        cross = x0 * y1 - x1 * y0
        area2 += cross
        cx += (x0 + x1) * cross
        cy += (y0 + y1) * cross
    if abs(area2) < 1e-12:
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        return (sum(xs) / n, sum(ys) / n)
    area = area2 / 2.0
    return (cx / (6 * area), cy / (6 * area))


def topojson_districts(path: Path) -> list[dict]:
    topo = json.loads(path.read_text())
    arcs = decode_arcs(topo)
    out: list[dict] = []
    for geom in topo["objects"]["districts"]["geometries"]:
        props = geom.get("properties", {})
        name = props.get("name")
        state = props.get("state")
        if not name or not state:
            continue
        rings: list[list[tuple[float, float]]] = []
        gtype = geom.get("type")
        if gtype == "Polygon":
            raw = geom["arcs"]
            for ring in raw:
                pts: list[tuple[float, float]] = []
                for idx in ring:
                    if isinstance(idx, int):
                        pts.extend(arcs[idx])
                    else:
                        for i, j in idx:
                            seg = arcs[i][::-1] if j < 0 else arcs[i]
                            pts.extend(seg)
                rings.append(pts)
        elif gtype == "MultiPolygon":
            for poly in geom["arcs"]:
                for ring in poly:
                    pts = []
                    for idx in ring:
                        if isinstance(idx, int):
                            pts.extend(arcs[idx])
                        else:
                            for i, j in idx:
                                seg = arcs[i][::-1] if j < 0 else arcs[i]
                                pts.extend(seg)
                    rings.append(pts)

        # area-weighted centroid over every ring
        total_area = 0.0
        sx = sy = 0.0
        for pts in rings:
            if len(pts) < 3:
                continue
            a2 = 0.0
            rx = ry = 0.0
            n = len(pts)
            for i in range(n):
                x0, y0 = pts[i]
                x1, y1 = pts[(i + 1) % n]
                cross = x0 * y1 - x1 * y0
                a2 += cross
                rx += (x0 + x1) * cross
                ry += (y0 + y1) * cross
            area = a2 / 2.0
            if abs(area) < 1e-12:
                continue
            total_area += area
            sx += rx / 6.0
            sy += ry / 6.0
        if abs(total_area) < 1e-9:
            continue
        lon, lat = sx / total_area, sy / total_area
        if not (6.0 < lat < 37.0) or not (68.0 < lon < 98.0):
            continue
        out.append({"district": name.strip(), "state": state.strip(),
                    "lon": round(lon, 5), "lat": round(lat, 5)})
    return out


# --------------------------------------------------------------------------- #
# weather
# --------------------------------------------------------------------------- #
# Open-Meteo caps a single request by the *volume* of data it returns, not by
# the number of parameters: we measured HTTP 400 "Your API call requests too
# much data" for 50 locations x 5 years x 8 variables, while 25 locations x 5
# years x 8 variables (~2.4 MB) is accepted. The free tier also enforces a
# *minutely* request limit (HTTP 429 "try again in one minute").
MAX_LOCATIONS_PER_REQUEST = 25


def fetch_weather_batch(
    locations: list[tuple[float, float]],
    start: str,
    end: str,
    tries: int = 6,
    pause: float = 70.0,
) -> list[dict | None]:
    """Fetch one daily series per location in a SINGLE API request.

    Open-Meteo accepts comma-separated latitude/longitude lists and returns an
    array of results - one per location. This matters enormously: the free
    archive API enforces a per-minute request limit (we measured HTTP 429
    after ~90 single-location requests), so 300 districts x 5 chunks = 1500
    requests is impossible, while 25 districts per request brings it to ~60.

    Two failure modes are handled explicitly, because both are silent if you
    only look at the return value:

    * HTTP 400 "requests too much data" - the batch is halved and retried,
      recursively, until it fits;
    * HTTP 429 - the request is retried after a back-off that respects the
      one-minute window the API asks for.

    Returns a list parallel to `locations`; entries are None on failure.
    """
    if not locations:
        return []
    if len(locations) > MAX_LOCATIONS_PER_REQUEST:
        out: list[dict | None] = []
        for i in range(0, len(locations), MAX_LOCATIONS_PER_REQUEST):
            out.extend(
                fetch_weather_batch(locations[i: i + MAX_LOCATIONS_PER_REQUEST], start, end)
            )
        return out

    params = ",".join(DAILY_VARS)
    lats = ",".join(f"{lat}" for lat, _ in locations)
    lons = ",".join(f"{lon}" for _, lon in locations)
    url = (
        f"{OPEN_METEO}?latitude={lats}&longitude={lons}&start_date={start}&end_date={end}"
        f"&daily={params}&timezone=Asia/Kolkata"
    )
    for attempt in range(tries):
        try:
            req = Request(url, headers={"User-Agent": "dhenu-research/1.0"})
            with urlopen(req, timeout=300) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            if isinstance(payload, dict):
                if payload.get("error"):
                    reason = str(payload.get("reason", ""))
                    if "too much data" in reason.lower() and len(locations) > 1:
                        mid = len(locations) // 2
                        return (fetch_weather_batch(locations[:mid], start, end)
                                + fetch_weather_batch(locations[mid:], start, end))
                    raise RuntimeError(f"open-meteo error: {reason}")
                payload = [payload]
            if isinstance(payload, list) and payload and "daily" in payload[0]:
                out: list[dict | None] = []
                for item in payload:
                    out.append(item.get("daily") if isinstance(item, dict) else None)
                # The API may return fewer items than requested.
                while len(out) < len(locations):
                    out.append(None)
                return out
            raise RuntimeError("unexpected open-meteo response shape")
        except HTTPError as exc:
            body = ""
            with contextlib.suppress(Exception):
                body = exc.read().decode("utf-8", "replace")
            if exc.code == 400 and "too much data" in body.lower() and len(locations) > 1:
                mid = len(locations) // 2
                print(f"   batch too large for {len(locations)} locations; splitting",
                      flush=True)
                return (fetch_weather_batch(locations[:mid], start, end)
                        + fetch_weather_batch(locations[mid:], start, end))
            if exc.code == 429:
                # The archive API enforces a *per-minute* request limit, so a
                # flat wait slightly longer than a minute is the right
                # response. An escalating back-off was strictly worse: the
                # quota had already reset, and every extra minute was a
                # minute of missing coverage.
                log_backoff = min(pause + 5 * attempt, 95)
                print(f"   rate limited (429); backing off {log_backoff:.0f}s", flush=True)
                time.sleep(log_backoff)
                continue
            print(f"   open-meteo HTTP {exc.code}: {body[:160]}", flush=True)
            time.sleep(10 + attempt * 10)
        except Exception as exc:
            print(f"   open-meteo failed: {str(exc)[:160]}", flush=True)
            time.sleep(10 + attempt * 10)
    return [None] * len(locations)


def season_window(season: str, crop_year: int) -> tuple[str, str]:
    sm, sy, em, ey = SEASON_WINDOWS[season]
    y0 = crop_year + sy
    y1 = crop_year + ey
    start = f"{y0}-{sm:02d}-01"
    # December runs to the 31st; every other month to its own last day.
    end = f"{y1}-12-31" if em == 12 else f"{y1:04d}-{em:02d}-{days_in_month(y1, em)}"
    return start, end


def days_in_month(year: int, month: int) -> int:
    if month == 2:
        return 29 if (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)) else 28
    return 30 if month in (4, 6, 9, 11) else 31


def aggregate_season(daily: dict, start: str, end: str) -> dict:
    """Seasonal aggregates over the [start, end] window."""
    times = daily.get("time", [])
    idx = [i for i, t in enumerate(times) if start <= t <= end]
    if not idx:
        return {}

    def series(name: str) -> list[float]:
        arr = daily.get(name) or []
        out = []
        for i in idx:
            v = arr[i] if i < len(arr) else None
            out.append(float(v) if v is not None else float("nan"))
        return out

    tmax = series("temperature_2m_max")
    tmin = series("temperature_2m_min")
    tmean = series("temperature_2m_mean")
    rain = series("precipitation_sum")
    rh = series("relative_humidity_2m_mean")
    rad = series("shortwave_radiation_sum")
    et0 = series("et0_fao_evapotranspiration")
    wind = series("wind_speed_10m_max")

    def clean(a):
        return [v for v in a if not math.isnan(v)]

    ctmax, ctmin, ctmean = clean(tmax), clean(tmin), clean(tmean)
    crain, crh, crad, cet0, cwind = clean(rain), clean(rh), clean(rad), clean(et0), clean(wind)
    if not ctmax or not ctmean:
        return {}

    # growing degree days, base 10 C
    gdd = 0.0
    for hi, lo in zip(ctmax, ctmin, strict=False):
        m = max(0.0, (hi + lo) / 2.0 - 10.0)
        gdd += m

    total_rain = sum(crain)
    rain_days = sum(1 for v in crain if v >= 2.4)
    heavy_days = sum(1 for v in crain if v >= 10.0)
    heat_days = sum(1 for v in ctmax if v >= 35.0)
    cool_nights = sum(1 for v in ctmin if v <= 15.0)
    dry_days = sum(1 for v in crain if v < 0.5)

    # moisture balance: rainfall minus atmospheric demand
    water_balance = total_rain - sum(cet0)

    return {
        "season_days": len(idx),
        "t_mean": round(statistics.fmean(ctmean), 3),
        "t_max_mean": round(statistics.fmean(ctmax), 3),
        "t_min_mean": round(statistics.fmean(ctmin), 3),
        "t_max_p90": round(sorted(ctmax)[int(0.9 * (len(ctmax) - 1))], 3),
        "t_min_p10": round(sorted(ctmin)[int(0.1 * (len(ctmin) - 1))], 3),
        "rain_total": round(total_rain, 2),
        "rain_days": rain_days,
        "heavy_rain_days": heavy_days,
        "dry_days": dry_days,
        "heat_days": heat_days,
        "cool_nights": cool_nights,
        "gdd10": round(gdd, 2),
        "rh_mean": round(statistics.fmean(crh), 3) if crh else "",
        "radiation_sum": round(sum(crad), 3) if crad else "",
        "et0_total": round(sum(cet0), 3) if cet0 else "",
        "wind_max": round(max(cwind), 3) if cwind else "",
        "water_balance": round(water_balance, 3),
    }


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/yield")
    ap.add_argument("--batch", type=int, default=MAX_LOCATIONS_PER_REQUEST,
                    help="locations per Open-Meteo request. The archive endpoint "
                         "rejects a request whose *volume* is too large (we "
                         "measured HTTP 400 at 50 locations x 5 years x 8 "
                         "variables), so this defaults to the largest batch that "
                         "is reliably accepted.")
    ap.add_argument("--start-year", type=int, default=1996)
    ap.add_argument("--end-year", type=int, default=2016)
    ap.add_argument("--max-districts", type=int, default=0, help="0 = all")
    ap.add_argument("--weather-only", action="store_true")
    ap.add_argument("--allow-missing-weather", action="store_true",
                    help="Keep production rows whose weather covariates could "
                         "not be fetched (the Open-Meteo archive enforces an "
                         "hourly request quota). The weather columns are left "
                         "empty and LightGBM's native NaN handling takes over, "
                         "instead of the dataset collapsing to whatever was "
                         "fetched before the quota closed.")
    ap.add_argument("--no-fetch", action="store_true",
                    help="Do not call the weather API at all - build the dataset "
                         "from whatever ERA5 chunks are already cached on disk. "
                         "Useful when the archive quota is exhausted.")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    raw = out / "_raw"
    raw.mkdir(parents=True, exist_ok=True)

    sources: dict = {}

    print("1/5 downloading crop production ...", flush=True)
    sha, size = download(CROP_PRODUCTION_URL, raw / "crop_production.csv")
    sources["crop_production"] = {"url": CROP_PRODUCTION_URL, "sha256": sha, "bytes": size}

    print("2/5 downloading district boundaries ...", flush=True)
    sha, size = download(DISTRICTS_URL, raw / "districts.topo.json")
    sources["districts_geojson"] = {"url": DISTRICTS_URL, "sha256": sha, "bytes": size}

    # ---------------- districts ----------------
    dist_path = out / "districts.csv"
    if dist_path.exists():
        districts = [
            {"district": r["district"], "state": r["state"],
             "lat": float(r["lat"]), "lon": float(r["lon"])}
            for r in csv.DictReader(dist_path.open())
        ]
        print(f"   reusing {len(districts)} districts")
    else:
        districts = topojson_districts(raw / "districts.topo.json")
        with dist_path.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["district", "state", "lat", "lon"])
            w.writeheader()
            w.writerows(districts)
        print(f"   decoded {len(districts)} district centroids")

    # ---------------- production ----------------
    print("3/5 parsing production table ...", flush=True)
    prod_rows = list(csv.DictReader((raw / "crop_production.csv").open()))
    centroid = {(d["state"].lower(), d["district"].lower()): d for d in districts}
    name_only: dict[str, list[dict]] = {}
    for d in districts:
        name_only.setdefault(d["district"].lower(), []).append(d)

    production = []
    unmatched = set()
    for r in prod_rows:
        state = r["State_Name"].strip()
        district = r["District_Name"].strip()
        season = r["Season"].strip()
        crop = r["Crop"].strip()
        try:
            year = int(r["Crop_Year"])
            area = float(r["Area"])
            production_t = float(r["Production"])
        except (TypeError, ValueError):
            continue
        if area <= 0 or production_t <= 0:
            continue
        d = centroid.get((state.lower(), district.lower()))
        if d is None:
            cands = name_only.get(district.lower()) or []
            d = next((c for c in cands if c["state"].lower() == state.lower()), None)
            if d is None and len(cands) == 1:
                d = cands[0]
        if d is None:
            unmatched.add((state, district))
            continue
        yield_t_ha = production_t / area
        if not (0.05 <= yield_t_ha <= 60.0):  # implausible -> data-entry noise
            continue
        production.append({
            "state": d["state"], "district": d["district"],
            "lat": d["lat"], "lon": d["lon"],
            "crop_year": year, "season": season, "crop": crop,
            "area_ha": round(area, 4), "production_t": round(production_t, 4),
            "yield_t_ha": round(yield_t_ha, 5),
        })
    print(f"   {len(production):,} usable production rows, {len(unmatched)} unmatched districts")

    # ---------------- district cap ----------------
    # Applied *before* production.csv is written so that the two files always
    # describe the same subset of districts.
    season_years: dict[tuple[str, str], set[int]] = {}
    for p in production:
        season_years.setdefault((p["district"], p["state"]), set()).add(p["crop_year"])

    row_counts: dict[tuple[str, str], int] = {}
    for p in production:
        k = (p["district"], p["state"])
        row_counts[k] = row_counts.get(k, 0) + 1
    needed = sorted(season_years, key=lambda k: -row_counts.get(k, 0))
    if args.max_districts:
        needed = needed[: args.max_districts]
        keep = set(needed)
        production = [p for p in production if (p["district"], p["state"]) in keep]
        season_years = {k: v for k, v in season_years.items() if k in keep}
        print(f"   capped to the {len(needed)} districts with the most production data "
              f"({len(production):,} rows)")

    with (out / "production.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(production[0].keys()))
        w.writeheader()
        w.writerows(production)

    # ---------------- weather ----------------
    # The ERA5 chunk cache on disk is the source of truth; `weather.csv` is
    # only a materialised view of it. The fetch step therefore runs whenever a
    # chunk is missing - even if that view already exists. Gating the fetch on
    # "weather.csv does not exist" meant a dataset built from a partially
    # fetched cache could never be completed afterwards.
    weather_path = out / "weather.csv"
    weather_rows: list[dict] = []
    chunk_start, chunk_end = args.start_year, args.end_year
    cache_dir = raw / "weather"
    cache_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def cache_key(district: str, state: str, c: int) -> str:
        return (f"{district.replace(' ', '_').replace('/', '-')}"
                f"__{state.replace(' ', '_')}__{c}.json")

    # ---- 1. which (district, chunk) pairs are still missing? --------------
    todo: list[tuple[str, str, int]] = []
    for district, state in needed:
        d = centroid.get((state.lower(), district.lower()))
        if d is None:
            continue
        years = season_years.get((district, state), set())
        hi = max(years) + 1 if years else chunk_end
        c = chunk_start
        while c <= hi:
            if not (cache_dir / cache_key(district, state, c)).exists():
                todo.append((district, state, c))
            c += 5

    total_chunks = len(todo)
    if args.no_fetch:
        print(f"4/5 --no-fetch: using only the {len(list(cache_dir.glob('*.json'))):,} "
              f"cached ERA5 chunks; {total_chunks:,} chunks will be left empty",
              flush=True)
        todo = []
    else:
        print(f"4/5 fetching ERA5 for {len(needed)} districts "
              f"({total_chunks} uncached chunks, batches of {args.batch}) ...", flush=True)

    # ---- 2. fetch in batches (one request = many locations) ---------------
    by_chunk: dict[int, list[tuple[str, str]]] = {}
    for district, state, c in todo:
        by_chunk.setdefault(c, []).append((district, state))

    fetched_ok = [0]
    for c, members in sorted(by_chunk.items()):
        e = min(c + 4, chunk_end)
        for i in range(0, len(members), args.batch):
            batch = members[i: i + args.batch]
            locs = []
            for district, state in batch:
                d = centroid[(state.lower(), district.lower())]
                locs.append((d["lat"], d["lon"]))
            payloads = fetch_weather_batch(locs, f"{c}-01-01", f"{e}-12-31")
            saved = 0
            for (district, state), payload in zip(batch, payloads, strict=False):
                if not payload:
                    continue
                fp = cache_dir / cache_key(district, state, c)
                try:
                    fp.write_text(json.dumps(payload))
                    saved += 1
                except Exception as exc:
                    # A silent `pass` here made a fetch that saved nothing
                    # look exactly like a successful one.
                    print(f"   could not write {fp.name}: {exc}", flush=True)
            fetched_ok[0] += saved
            print(f"   chunk {c}: {min(i + args.batch, len(members))}/{len(members)} "
                  f"districts, {saved} chunks saved "
                  f"({fetched_ok[0]} total, {time.time() - t0:.0f}s)", flush=True)

    # ---- 3. aggregate every cached chunk into seasonal features -----------
    print("   aggregating seasonal features ...", flush=True)
    weather_rows = []  # rebuilt from the chunks - never appended to
    for district, state in needed:
        d = centroid.get((state.lower(), district.lower()))
        if d is None:
            continue
        years = season_years.get((district, state), set())
        hi = max(years) + 1 if years else chunk_end
        chunks = []
        c = chunk_start
        while c <= hi:
            fp = cache_dir / cache_key(district, state, c)
            if fp.exists():
                with contextlib.suppress(Exception):
                    chunks.append(json.loads(fp.read_text()))
            c += 5
        if not chunks:
            continue
        daily = {"time": []}
        for key in DAILY_VARS:
            daily[key] = []
        for payload in chunks:
            n = len(payload.get("time", []))
            for key in DAILY_VARS:
                arr = payload.get(key) or []
                daily[key].extend(list(arr) + [None] * (n - len(arr)))
            daily["time"].extend(payload.get("time", []))
        for year in sorted(years):
            for season in SEASON_WINDOWS:
                s, e = season_window(season, year)
                agg = aggregate_season(daily, s, e)
                if not agg:
                    continue
                row = {"district": district, "state": state,
                       "lat": d["lat"], "lon": d["lon"],
                       "crop_year": year, "season": season}
                row.update(agg)
                weather_rows.append(row)
        del daily

    with weather_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(weather_rows[0].keys()))
        w.writeheader()
        w.writerows(weather_rows)
    print(f"   {len(weather_rows):,} seasonal weather rows "
          f"({time.time() - t0:.0f}s)")

    # ---------------- merge ----------------
    print("5/5 merging ...", flush=True)
    wx = {(r["district"], r["state"], r["crop_year"], r["season"]): r for r in weather_rows}
    fields = [
        "state", "district", "lat", "lon", "crop_year", "season", "crop",
        "area_ha", "production_t", "yield_t_ha",
        "t_mean", "t_max_mean", "t_min_mean", "t_max_p90", "t_min_p10",
        "rain_total", "rain_days", "heavy_rain_days", "dry_days",
        "heat_days", "cool_nights", "gdd10", "rh_mean", "radiation_sum",
        "et0_total", "wind_max", "water_balance",
    ]
    merged, missing = [], 0
    for p in production:
        w = wx.get((p["district"], p["state"], p["crop_year"], p["season"]))
        if w is None:
            missing += 1
            if not args.allow_missing_weather:
                continue
            # Keep the row with empty weather covariates. LightGBM handles
            # missing values natively (it learns a default direction per
            # feature), so the model degrades gracefully instead of the
            # dataset silently shrinking to whatever the API happened to
            # return before the quota closed.
        row = dict(p)
        for k in fields[10:]:
            row[k] = (w or {}).get(k, "")
        merged.append(row)

    with (out / "dataset.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(merged)

    sources["open_meteo_archive"] = {
        "url": OPEN_METEO,
        "variables": DAILY_VARS,
        "coverage": f"{args.start_year}-{args.end_year}",
        "note": "ERA5 reanalysis daily series (Open-Meteo archive API)",
    }
    (out / "sources.json").write_text(json.dumps(sources, indent=2))

    print(f"\nDONE  rows={len(merged):,}  (no weather: {missing:,})")
    print(f"  {out / 'dataset.csv'}")
    crops = len({r['crop'] for r in merged})
    print(f"  districts={len({r['district'] for r in merged})}  crops={crops}  "
          f"years={min(r['crop_year'] for r in merged)}-{max(r['crop_year'] for r in merged)}")


if __name__ == "__main__":
    main()
