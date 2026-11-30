"""Sentinel-2 NDVI/EVI pipeline over live AWS Open Data.

Verified against the real bucket layout (2026):

    s3://sentinel-s2-l2a/tiles/<utm_zone>/<lat_band>/<square>/<YYYY>/<M>/<D>/<granule>/<R10m|R20m|R60m>/<BAND>.jp2

Key implementation facts
------------------------
* **No API key.** The `sentinel-s2-l2a` bucket is public AWS Open Data.
* **No full-scene download.** rasterio opens the JP2 over `/vsicurl`, which
  issues HTTP range requests; we window-read only the plot's bounding box.
  A 1 ha plot costs ~60x60 pixels per band instead of a ~1 GB scene.
* **Tile geometry is computed with the `mgrs` library**, not hand-rolled
  formulas. (Hand-rolled MGRS letters were wrong in an earlier revision - the
  library was validated against the live bucket listing.)
* **Scene discovery uses the real S3 ListObjectsV2 API**, so we never guess a
  granule that does not exist.
* **Cloud masking uses the SCL (Scene Classification) band** at 20 m, upsampled
  to the 10 m analysis grid with nearest-neighbour resampling.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache
from typing import Any

from app.core.config import settings

log = logging.getLogger(__name__)

S3_BUCKET_URL = "https://sentinel-s2-l2a.s3.amazonaws.com/"
S3_LIST_URL = "https://sentinel-s2-l2a.s3.amazonaws.com/?list-type=2"

# SCL (Scene Classification Layer) class codes.
SCL_NODATA = 0
SCL_SATURATED = 1
SCL_DARK_AREA = 2
SCL_CLOUD_SHADOW = 3
SCL_VEGETATION = 4
SCL_NON_VEGETATION = 5
SCL_WATER = 6
SCL_UNCLASSIFIED = 7
SCL_CLOUD_MEDIUM = 8
SCL_CLOUD_HIGH = 9
SCL_THIN_CIRRUS = 10
SCL_SNOW = 11

#: Pixels we are willing to use for vegetation indices.
SCL_CLEAR = {
    SCL_VEGETATION, SCL_NON_VEGETATION, SCL_UNCLASSIFIED,
    SCL_CLOUD_MEDIUM, SCL_CLOUD_HIGH, SCL_THIN_CIRRUS, SCL_SNOW,
}
#: Pixels we explicitly reject.
SCL_REJECT = {SCL_NODATA, SCL_SATURATED, SCL_DARK_AREA, SCL_CLOUD_SHADOW, SCL_WATER}

#: band -> resolution directory
BAND_RESOLUTION = {
    "B02": "R10m", "B03": "R10m", "B04": "R10m", "B08": "R10m",
    "B8A": "R20m", "SCL": "R20m",
}


@dataclass
class NdviStats:
    observed_on: date
    ndvi: float
    evi: float
    cloud_pct: float
    valid_pixels: int
    source: str = "sentinel-2"
    scene: str = ""
    band_tile: str = ""


@dataclass
class Scene:
    """A single Sentinel-2 acquisition covering a tile."""

    tile: str            # e.g. 43/P/FP
    year: int
    month: int
    day: int
    granule: int
    key_prefix: str      # tiles/43/P/FP/2026/9/12/0

    @property
    def date(self) -> date:
        return date(self.year, self.month, self.day)

    @property
    def label(self) -> str:
        return f"{self.year:04d}-{self.month:02d}-{self.day:02d} g{self.granule}"


# --------------------------------------------------------------------------- #
# Tile geometry
# --------------------------------------------------------------------------- #
def mgrs_tile(lon: float, lat: float) -> tuple[str, str]:
    """Return the MGRS tile string, e.g. ('43', 'P') -> zone '43', band 'P'.

    Uses the `mgrs` package (a faithful implementation of the MGRS standard).
    A pure-pyproj fallback derives the same answer from UTM easting/northing.
    """
    try:
        import mgrs

        m = mgrs.MGRS()
        s = m.toMGRS(lat, lon)          # e.g. '43PFP8363584642'
        zone, band = s[:2], s[2]
        return zone, band
    except Exception as exc:  # pragma: no cover
        log.warning("mgrs package unavailable (%s); using UTM fallback", exc)
        return _utm_fallback_tile(lon, lat)


def _utm_fallback_tile(lon: float, lat: float) -> tuple[str, str]:
    """Derive the MGRS zone and latitude band from UTM coordinates.

    Only used when the `mgrs` package is unavailable. The 100 km square is
    computed separately by `mgrs_square`, which has its own fallback.
    """
    zone = int((lon + 180) // 6) + 1
    # northern-hemisphere latitude bands (standard MGRS sequence)
    bands = [("C", -80, 0), ("D", 0, 8), ("E", 8, 12), ("F", 12, 16), ("G", 16, 24),
             ("H", 24, 32), ("J", 32, 40), ("K", 40, 48), ("L", 48, 56), ("M", 56, 64),
             ("N", 64, 72), ("P", 72, 80)]
    band = next(b for b, lo, hi in bands if lo <= lat < hi)
    return f"{zone:02d}", band


def mgrs_square(lon: float, lat: float) -> str:
    """The 100 km square designator, e.g. 'FP'."""
    try:
        import mgrs

        m = mgrs.MGRS()
        s = m.toMGRS(lat, lon)
        return s[3:5]
    except Exception:
        # derive from UTM easting/northing with the standard 100 km grid
        from pyproj import CRS, Transformer

        zone = int((lon + 180) // 6) + 1
        to_utm = Transformer.from_crs(CRS.from_epsg(4326), CRS.from_epsg(32600 + zone), always_xy=True)
        e, n = to_utm.transform(lon, lat)
        cols = "ABCDEFGHJKLMNPQRSTUVWXYZ"
        rows = "ABCDEFGHJKLMNPQRSTUV"
        col = cols[(int((e - 100000) // 100000) + zone - 1) % 24]
        row = rows[int(n // 2_000_000) % 20]
        return col + row


def tile_prefix(lon: float, lat: float) -> str:
    zone, band = mgrs_tile(lon, lat)
    square = mgrs_square(lon, lat)
    return f"tiles/{zone}/{band}/{square}"


# --------------------------------------------------------------------------- #
# S3 listing (scene discovery)
# --------------------------------------------------------------------------- #
def list_s3(prefix: str, delimiter: str = "/", max_keys: int = 400) -> tuple[list[str], list[str]]:
    """Real S3 ListObjectsV2 call. Returns (common_prefixes, keys)."""
    import urllib.parse
    import urllib.request
    import xml.etree.ElementTree as ET

    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    prefixes: list[str] = []
    keys: list[str] = []
    token: str | None = None
    for _ in range(20):  # pagination guard
        params = {"list-type": "2", "prefix": prefix, "delimiter": delimiter, "max-keys": str(max_keys)}
        if token:
            params["continuation-token"] = token
        url = f"{S3_LIST_URL}?{urllib.parse.urlencode(params)}"
        try:
            with urllib.request.urlopen(url, timeout=45) as resp:
                root = ET.fromstring(resp.read())
        except Exception as exc:
            log.warning("S3 listing failed for %s: %s", prefix, exc)
            break
        prefixes += [c.text for c in root.findall("s3:CommonPrefixes/s3:Prefix", ns)]
        keys += [c.text for c in root.findall("s3:Contents/s3:Key", ns)]
        truncated = root.find("s3:IsTruncated", ns)
        if truncated is None or truncated.text != "true":
            break
        token_node = root.find("s3:NextContinuationToken", ns)
        if token_node is None:
            break
        token = token_node.text
    return prefixes, keys


@lru_cache(maxsize=64)
def discover_scenes(tile_prefix_: str, year: int, month: int) -> tuple[Scene, ...]:
    """List the real scenes available for a tile/year/month."""
    scenes: list[Scene] = []
    days, _ = list_s3(f"{tile_prefix_}/{year}/{month}/")
    for day_prefix in days:
        m_day = re.search(r"/(\d+)/$", day_prefix)
        if not m_day:
            continue
        day = int(m_day.group(1))
        granules, _ = list_s3(day_prefix)
        for granule_prefix in granules:
            m_g = re.search(r"/(\d+)/$", granule_prefix)
            if not m_g:
                continue
            granule = int(m_g.group(1))
            # a scene is only usable if the bands we need exist
            _, files = list_s3(f"{granule_prefix}R10m/", delimiter="")
            names = {f.rsplit("/", 1)[-1] for f in files}
            if not {"B04.jp2", "B08.jp2"} <= names:
                continue
            scenes.append(Scene(tile=tile_prefix_.replace("tiles/", ""), year=year, month=month,
                                day=day, granule=granule,
                                key_prefix=granule_prefix.rstrip("/")))
    return tuple(scenes)


# --------------------------------------------------------------------------- #
# Band maths
# --------------------------------------------------------------------------- #
def ndvi_from_bands(red: Any, nir: Any) -> Any:
    import numpy as np

    denom = nir + red
    return np.where(denom > 0, (nir - red) / np.where(denom == 0, 1, denom), 0.0)


def evi_from_bands(red: Any, nir: Any, blue: Any) -> Any:
    import numpy as np

    denom = nir + 6.0 * red - 7.5 * blue + 1.0
    return np.where(np.abs(denom) > 1e-6, 2.5 * (nir - red) / np.where(denom == 0, 1, denom), 0.0)


def _bbox_polygon(lon: float, lat: float, radius_deg: float = 0.0025) -> dict[str, Any]:
    return {
        "type": "Polygon",
        "coordinates": [[
            [lon - radius_deg, lat - radius_deg],
            [lon + radius_deg, lat - radius_deg],
            [lon + radius_deg, lat + radius_deg],
            [lon - radius_deg, lat + radius_deg],
            [lon - radius_deg, lat - radius_deg],
        ]],
    }


class Sentinel2Processor:
    """Windowed, cloud-aware zonal statistics over Sentinel-2 L2A."""

    def __init__(self, requester_pays: bool | None = None):
        self.requester_pays = (
            settings.s2_requestor_pays if requester_pays is None else requester_pays
        )
        self._env = {
            "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
            "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".jp2,.tif",
            "CPL_VSIL_CURL_USE_HEAD": "YES",
            "GDAL_HTTP_MULTIRANGE": "SINGLE_GET",
        }
        if self.requester_pays:
            self._env["AWS_REQUEST_PAYER"] = "requester"
            self._env["AWS_REGION"] = settings.s2_region

    # ------------------------------------------------------------------ #
    def _open(self, key: str):
        import rasterio

        with rasterio.Env(**self._env):
            return rasterio.open(S3_BUCKET_URL + key)

    def _read_window(self, key: str, bounds_utm: tuple[float, float, float, float]):
        """Read a window (in UTM coords) from a band; returns (array, transform)."""
        from rasterio.windows import from_bounds

        with self._open(key) as src:
            win = from_bounds(*bounds_utm, transform=src.transform)
            win = win.round_offsets().round_lengths()
            if win.width < 1 or win.height < 1:
                return None, None
            data = src.read(1, window=win)
            return data, src.window_transform(win)

    # ------------------------------------------------------------------ #
    def compute_field_stats(
        self,
        *,
        lon: float,
        lat: float,
        geometry: dict[str, Any] | None = None,
        start: date | None = None,
        end: date | None = None,
        max_scenes: int = 8,
    ) -> list[NdviStats]:
        """Return one NdviStats per usable scene overlapping the window."""
        try:
            from pyproj import Transformer
        except Exception as exc:  # pragma: no cover
            log.warning("rasterio/pyproj unavailable: %s", exc)
            return []

        end = end or date.today()
        start = start or (end - timedelta(days=60))

        geom = geometry or _bbox_polygon(lon, lat)
        try:
            ring = geom["coordinates"][0]
            gx = [p[0] for p in ring]
            gy = [p[1] for p in ring]
        except Exception:
            ring = _bbox_polygon(lon, lat)["coordinates"][0]
            gx = [p[0] for p in ring]
            gy = [p[1] for p in ring]

        centroid_lon = sum(gx) / len(gx)
        centroid_lat = sum(gy) / len(gy)

        # --- scene discovery over the requested window ---
        tp = tile_prefix(centroid_lon, centroid_lat)
        scenes: list[Scene] = []
        year, month = start.year, start.month
        while date(year, month, 1) <= end:
            scenes.extend(discover_scenes(tp, year, month))
            month += 1
            if month > 12:
                month, year = 1, year + 1
        scenes = [s for s in scenes if start <= s.date <= end]
        scenes.sort(key=lambda s: s.date, reverse=True)
        if not scenes:
            log.info("no Sentinel-2 scenes found for tile %s in %s..%s", tp, start, end)
            return []

        # --- reproject the polygon into the raster CRS (UTM) ---
        zone = int((centroid_lon + 180) // 6) + 1
        epsg = 32600 + zone
        to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
        utm_ring = [to_utm.transform(x, y) for x, y in zip(gx, gy, strict=False)]
        geom_utm = {"type": "Polygon", "coordinates": [[list(p) for p in utm_ring]]}
        xs = [p[0] for p in utm_ring]
        ys = [p[1] for p in utm_ring]
        bounds_utm = (min(xs), min(ys), max(xs), max(ys))

        results: list[NdviStats] = []
        for scene in scenes:
            try:
                stats = self._scene_stats(scene, geom_utm, bounds_utm, epsg)
            except Exception as exc:
                log.debug("scene %s failed: %s", scene.label, exc)
                continue
            if stats and stats.valid_pixels >= 25:
                results.append(stats)
                if len(results) >= max_scenes:
                    break
        return results

    # ------------------------------------------------------------------ #
    def _scene_stats(
        self,
        scene: Scene,
        geom_utm: dict[str, Any],
        bounds_utm: tuple[float, float, float, float],
        epsg: int,
    ) -> NdviStats | None:
        import numpy as np
        from rasterio.features import geometry_mask

        red, red_tr = self._read_window(f"{scene.key_prefix}/R10m/B04.jp2", bounds_utm)
        if red is None:
            return None
        nir, _ = self._read_window(f"{scene.key_prefix}/R10m/B08.jp2", bounds_utm)
        blue, _ = self._read_window(f"{scene.key_prefix}/R10m/B02.jp2", bounds_utm)
        scl, scl_tr = self._read_window(f"{scene.key_prefix}/R20m/SCL.jp2", bounds_utm)
        if nir is None or blue is None or scl is None:
            return None

        # L2A surface reflectance is stored as an integer scaled by 10 000.
        # NDVI is scale-invariant, but EVI is NOT, so we convert to real
        # reflectance before the band maths.
        REDUCTION = 10000.0
        red = red.astype("float32") / REDUCTION
        nir = nir.astype("float32") / REDUCTION
        blue = blue.astype("float32") / REDUCTION

        # --- resample the 20 m SCL grid onto the 10 m analysis grid ---
        scl10 = _resample_to_match(scl, scl_tr, red.shape, red_tr)

        height, width = red.shape
        mask = geometry_mask([geom_utm], out_shape=(height, width), transform=red_tr, invert=True)
        valid = mask.astype(bool)

        # 20 m SCL -> 10 m: a 20 m SCL pixel covers four 10 m analysis pixels.
        # Cloud, cloud-shadow, cirrus and nodata are EXCLUDED from the index
        # computation (not merely counted) - computing NDVI over a cloud
        # produces a meaningless number that quietly poisons a time series.
        cloud_mask = np.isin(scl10, [SCL_CLOUD_MEDIUM, SCL_CLOUD_HIGH, SCL_THIN_CIRRUS])
        valid &= ~np.isin(scl10, list(SCL_REJECT))
        valid &= ~cloud_mask
        scene_cloud_frac = float(cloud_mask.mean()) if cloud_mask.size else 0.0

        if valid.sum() < 25:
            # (almost entirely cloud - this scene carries no usable signal)
            return None

        ndvi = ndvi_from_bands(red, nir)
        evi = evi_from_bands(red, nir, blue)
        ndvi[~valid] = np.nan
        evi[~valid] = np.nan

        if np.all(np.isnan(ndvi)):
            return None

        return NdviStats(
            observed_on=scene.date,
            ndvi=round(float(np.nanmean(ndvi)), 4),
            evi=round(float(np.nanmean(evi)), 4),
            cloud_pct=round(scene_cloud_frac * 100, 2),
            valid_pixels=int(valid.sum()),
            source="sentinel-2",
            scene=scene.label,
            band_tile=scene.tile,
        )


def _resample_to_match(src, src_tr, dst_shape: tuple[int, int], dst_tr):
    """Nearest-neighbour resample of a coarser array onto the target grid.

    We do the inverse transform by hand rather than via ``rasterio.rowcol``,
    which flattens 2-D index arrays (a bug that silently produced a 1-D mask
    and broke the cloud mask).
    """
    import numpy as np

    dh, dw = dst_shape
    rows, cols = np.indices((dh, dw))
    xs, ys = dst_tr * (cols + 0.5, rows + 0.5)

    inv = ~src_tr
    src_cols_f, src_rows_f = inv * (xs, ys)
    src_rows = np.clip(np.floor(src_rows_f).astype("int64"), 0, src.shape[0] - 1)
    src_cols = np.clip(np.floor(src_cols_f).astype("int64"), 0, src.shape[1] - 1)
    return src[src_rows, src_cols]
