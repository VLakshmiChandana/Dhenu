"""Crop yield forecaster: gradient-boosted trees + conformal prediction intervals.

Why conformal intervals? A point prediction alone is operationally useless for
a farmer ("you will get 3.2 t/ha" -> is that good?). We fit a *split* conformal
quantile on a held-out calibration split, which gives a distribution-free
coverage guarantee (>= 1-alpha) without assuming any error distribution.

The model degrades gracefully: LightGBM -> sklearn GradientBoosting -> a
physically-plausible prior (state x crop x season means), so the endpoint never
returns a 500 just because a dependency is missing.
"""
from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.core.config import settings
from app.ml.features import FEATURE_ORDER, season_onehot
from app.ml.registry import registry as default_registry

log = logging.getLogger(__name__)

# Season priors (t/ha) used by the fallback prior model.
PRIOR: dict[tuple[str, str], float] = {
    ("rice", "kharif"): 3.6, ("rice", "rabi"): 4.1, ("rice", "zaid"): 2.8,
    ("wheat", "rabi"): 4.4, ("wheat", "kharif"): 2.4,
    ("cotton", "kharif"): 1.6, ("cotton", "rabi"): 1.9,
    ("maize", "kharif"): 3.1, ("maize", "rabi"): 4.6,
    ("sugarcane", "kharif"): 55.0, ("sugarcane", "rabi"): 60.0,
}


@dataclass
class YieldForecastOut:
    crop: str
    season: str
    year: int
    predicted_t_ha: float
    interval_lo: float
    interval_hi: float
    confidence: float
    model_version: str
    feature_contributions: dict[str, float] | None = None


class YieldForecaster:
    def __init__(self, reg=default_registry, name: str | None = None):
        self.reg = reg
        self.name = name or settings.yield_model_name
        self._model = None
        self._calib_residuals: list[float] = []
        self._alpha = 0.15
        self._version = "prior-v1"
        self._feature_order: list[str] = list(FEATURE_ORDER)
        self._crop_mean: dict[str, float] = {}
        self._crop_mean_default = 0.0

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        art = self.reg.get(self.name)
        path = str(art.resolved_path())

        # The registry points at the *fitted estimator* (a .joblib file). The
        # metadata sidecar next to it carries the conformal residuals and the
        # feature order, which are needed to build prediction intervals.
        meta: dict = {}
        meta_path = path[:-len(".joblib")] + ".json" if path.endswith(".joblib") else None
        if meta_path:
            try:
                meta = json.loads(Path(meta_path).read_text())
            except Exception as exc:  # pragma: no cover
                log.warning("yield model metadata unreadable (%s)", exc)

        if path.endswith(".json"):
            with open(path) as fh:
                payload = json.loads(fh.read())
            self._model = payload
            self._calib_residuals = payload.get("calib_residuals", [])
            self._alpha = payload.get("alpha", 0.15)
            self._version = art.version
            self._feature_order = list(payload.get("feature_order") or FEATURE_ORDER)
            self._crop_mean = dict(payload.get("crop_mean_yield") or {})
            self._crop_mean_default = float(payload.get("crop_mean_yield_default") or 0.0)
            return

        if path.endswith(".joblib"):
            try:
                import joblib

                estimator = joblib.load(path)
                kind = meta.get("kind", "lgbm")
                self._model = (kind, estimator)
                self._version = art.version
                log.info("yield model loaded: %s (%s)", art.version, kind)
            except Exception as exc:  # pragma: no cover
                log.warning("yield model failed to load (%s); using prior", exc)
                self._model = ("prior", None)
                self._version = "prior-v1"
            self._calib_residuals = meta.get("calib_residuals", [])
            self._alpha = meta.get("alpha", 0.15)
            self._feature_order = list(meta.get("feature_order") or FEATURE_ORDER)
            self._crop_mean = dict(meta.get("crop_mean_yield") or {})
            self._crop_mean_default = float(meta.get("crop_mean_yield_default") or 0.0)
            return

        try:
            import lightgbm as lgb

            booster = lgb.Booster(model_file=path)
            self._model = ("lgbm", booster)
            self._version = art.version
        except Exception as exc:  # pragma: no cover
            log.warning("lightgbm unavailable (%s); using sklearn fallback", exc)
            try:
                import joblib

                self._model = ("sklearn", joblib.load(path))
                self._version = art.version
            except Exception:
                self._model = ("prior", None)
                self._version = "prior-v1"

    def _contributions(self, estimator, order: list[str]) -> dict[str, float] | None:
        """Per-feature importance, whichever API the backend exposes.

        LightGBM's sklearn wrapper exposes ``feature_importances_``; the native
        ``Booster`` exposes ``feature_importance(importance_type="gain")``.
        """
        imp = None
        if hasattr(estimator, "feature_importances_"):
            imp = np.asarray(estimator.feature_importances_, dtype=np.float64)
        elif hasattr(estimator, "booster_") and hasattr(estimator.booster_, "feature_importance"):
            imp = np.asarray(
                estimator.booster_.feature_importance(importance_type="gain"), dtype=np.float64
            )
        elif hasattr(estimator, "feature_importance"):
            imp = np.asarray(
                estimator.feature_importance(importance_type="gain"), dtype=np.float64
            )
        if imp is None or len(imp) != len(order):
            return None
        return {order[i]: float(imp[i]) for i in range(len(imp))}

    def _predict_raw(self, feats: dict[str, float]) -> tuple[float, dict[str, float] | None]:
        self._ensure_loaded()
        # The model consumes the feature order it was *fitted* on, which is
        # recorded in its artifact. Using the module-level FEATURE_ORDER here
        # would silently feed the estimator a different vector if the two ever
        # diverged - and the predictions would still look like plausible
        # numbers, which is the worst kind of bug.
        order = self._feature_order
        x = np.array([[feats.get(k, 0.0) for k in order]], dtype=np.float64)
        kind = self._model[0] if isinstance(self._model, tuple) else "json"

        if kind == "lgbm":
            estimator = self._model[1]
            pred = float(estimator.predict(x)[0])
            contrib = self._contributions(estimator, order)
            return pred, contrib
        if kind == "sklearn":
            estimator = self._model[1]
            pred = float(estimator.predict(x)[0])
            contrib = self._contributions(estimator, order)
            return pred, contrib
        if kind == "json":
            payload = self._model
            w = payload.get("weights", {})
            pred = float(sum(w.get(k, 0.0) * feats.get(k, 0.0) for k in w) + payload.get("intercept", 0.0))
            return pred, None
        # prior fallback: nudged by rainfall/NDVI signals
        crop = feats.get("_crop", "").lower()
        season = feats.get("_season", "kharif").lower()
        base = PRIOR.get((crop, season), 3.0)
        moisture = (feats.get("w_precip_sum", 0.0) - 600.0) / 1200.0
        vigour = (feats.get("n_ndvi_mean", 0.4) - 0.4) * 2.0
        pred = max(0.3, base * (1 + 0.18 * max(-1, min(1, moisture)) + 0.15 * max(-1, min(1, vigour))))
        return pred, None

    def _conformal_half_width(self, n_features: int) -> float:
        if not self._calib_residuals:
            return 0.6
        q = math.ceil((1 - self._alpha) * len(self._calib_residuals))
        q = min(max(q, 1), len(self._calib_residuals))
        return float(np.sort(self._calib_residuals)[q - 1])

    def forecast(
        self,
        *,
        feats: dict[str, float],
        crop: str,
        season: str,
        year: int,
    ) -> YieldForecastOut:
        self._ensure_loaded()
        f = dict(feats)
        f["_crop"] = crop
        f["_season"] = season
        # The season one-hot and the target-encoded crop productivity are part
        # of the canonical feature space, so they are (re)applied here from
        # the model artifact rather than trusted from the caller.
        f.update(season_onehot(season))
        key = (crop or "").strip().lower()
        f["crop_mean_yield"] = float(self._crop_mean.get(key, self._crop_mean_default))
        pred, contrib = self._predict_raw(f)
        pred = max(0.0, float(pred))
        half = self._conformal_half_width(len(f))
        return YieldForecastOut(
            crop=crop,
            season=season,
            year=year,
            predicted_t_ha=round(pred, 3),
            interval_lo=round(max(0.0, pred - half), 3),
            interval_hi=round(pred + half, 3),
            confidence=round(1 - self._alpha, 3),
            model_version=self._version,
            feature_contributions=contrib,
        )


forecaster = YieldForecaster()
