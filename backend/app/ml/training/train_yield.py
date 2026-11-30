"""Train the yield forecaster on REAL district-level data, with split-conformal
calibration and a spatially grouped validation split.

    python -m app.ml.training.train_yield --data ../data/yield/dataset.csv

Why the split matters (this is the single most common mistake in yield
modelling): a **random row split leaks**. Neighbouring districts share weather
and soil, so a randomly held-out row is nearly a duplicate of a training row
and the score is inflated. The primary split here is therefore **grouped by
district**, so the test set is districts the model has never seen - which is
the only split that answers "will this work in a district I have not trained
on?". A temporal backtest (the last N years) is reported alongside it.

The interval is split conformal: residuals on a calibration slice of the
training period, empirical quantile with the finite-sample correction. The
guarantee is marginal coverage under exchangeability, not per-point coverage.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

# Columns that are identifiers rather than features.
NON_FEATURES = {"state", "district", "crop_year", "crop", "season", "year",
                "lat", "lon", "area_ha", "production_t", "yield_t_ha"}

# The crop/season identities are the most predictive categorical signals and
# must be kept - they are encoded, not dropped.
CATEGORICAL = ["crop", "season"]
TARGET_COLS = ["crop", "season"]


def load_dataset(path: Path):
    import pandas as pd

    df = pd.read_csv(path)
    if "yield_t_ha" not in df.columns:
        raise SystemExit("dataset must contain 'yield_t_ha'")
    return df


def build_features(df, crop_mean: dict[str, float] | None = None,
                   crop_mean_default: float = 0.0):
    """Encode the frame into a numeric matrix in the canonical feature space.

    The columns produced are exactly `app.ml.features.YIELD_FEATURES` - the
    same names the serving path builds. Getting this wrong is silent and
    catastrophic: a model fitted on one feature order and fed another still
    returns numbers, they are just meaningless. So the order is *not* derived
    from the CSV columns - it is taken from the shared definition.

    ``crop_mean_yield`` is a target encoding: the mean yield of each crop
    computed on the **training fold only** and handed in by the caller, so
    the test fold never leaks into it.
    """

    from app.ml.features import YIELD_FEATURES, features_from_dataset_row

    y = df["yield_t_ha"].to_numpy(dtype=np.float64)
    crop_mean = crop_mean or {}

    rows = df.to_dict("records")
    vectors = []
    for r in rows:
        feats = features_from_dataset_row(r)
        key = str(r.get("crop", "")).strip().lower()
        feats["crop_mean_yield"] = float(crop_mean.get(key, crop_mean_default))
        vectors.append([feats.get(name, 0.0) for name in YIELD_FEATURES])

    X = np.asarray(vectors, dtype=np.float64)
    X = np.where(np.isfinite(X), X, 0.0)
    return X, y, list(YIELD_FEATURES), list(NON_FEATURES)


def crop_target_encoding(df) -> tuple[dict[str, float], float]:
    """Mean yield per crop (and the global mean) - fit on the training fold only."""

    stats = df.groupby(df["crop"].astype(str).str.strip().str.lower())["yield_t_ha"]
    means = {str(k): float(v) for k, v in stats.mean().items()}
    default = float(df["yield_t_ha"].mean())
    return means, default


def fit_model(X: np.ndarray, y: np.ndarray, seed: int = 42):
    try:
        import lightgbm as lgb

        model = lgb.LGBMRegressor(
            n_estimators=700,
            learning_rate=0.035,
            num_leaves=48,
            max_depth=-1,
            min_child_samples=40,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=0.2,
            reg_lambda=2.0,
            random_state=seed,
            n_jobs=2,
            verbose=-1,
        )
        model.fit(X, y)
        return "lgbm", model
    except Exception as exc:  # pragma: no cover
        log.warning("lightgbm unavailable (%s); using sklearn HistGradientBoosting", exc)
        from sklearn.ensemble import HistGradientBoostingRegressor

        model = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, random_state=seed)
        model.fit(X, y)
        return "sklearn", model


def predict(model, X: np.ndarray) -> np.ndarray:
    """Predict with either a ``(kind, estimator)`` tuple or a bare estimator.

    ``fit_model`` returns a tuple so the caller can record which backend was
    used, but the estimator is also passed around on its own - indexing a bare
    ``LGBMRegressor`` with ``[1]`` is a TypeError, so both shapes are accepted.
    """
    est = model[1] if isinstance(model, tuple) else model
    return np.asarray(est.predict(X), dtype=np.float64)


def conformal_half_width(residuals: np.ndarray, alpha: float) -> float:
    """Split-conformal half-width with the finite-sample correction.

    q = ceil((n + 1) * (1 - alpha)) / n, clipped to the available residuals.
    """
    n = len(residuals)
    q = min(max(math.ceil((n + 1) * (1 - alpha)), 1), n)
    return float(np.sort(residuals)[q - 1])


def regression_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    from app.ml.eval.metrics import regression_metrics as _rm

    return _rm(y, pred)


def evaluate(df, split_name: str, seed: int = 42, alpha: float = 0.15) -> dict:
    """Train + evaluate on one split definition."""
    from sklearn.model_selection import GroupShuffleSplit

    groups = df["district"].astype(str).to_numpy()
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    tr_idx, te_idx = next(gss.split(df, df["yield_t_ha"], groups))
    train_df = df.iloc[tr_idx].reset_index(drop=True)
    test_df = df.iloc[te_idx].reset_index(drop=True)

    log.info("[%s] train=%d rows (%d districts) | test=%d rows (%d districts)",
             split_name, len(train_df), train_df["district"].nunique(),
             len(test_df), test_df["district"].nunique())

    # Target encoding is fitted on the training districts only, then applied
    # unchanged to the held-out districts.
    crop_mean, crop_default = crop_target_encoding(train_df)
    Xtr, ytr, cols, _ = build_features(train_df, crop_mean, crop_default)
    Xte, yte, _, _ = build_features(test_df, crop_mean, crop_default)

    # Split conformal, calibrated on a *grouped* hold-out of the training
    # districts. A random row slice of the training data would give residuals
    # from districts the model was fitted on, and the resulting interval would
    # be too narrow for the deployment case (a district the model has never
    # seen). Calibrating on unseen districts keeps the marginal-coverage
    # guarantee meaningful for the way the model is actually used.
    inner = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed + 7)
    fit_pos, cal_pos = next(
        inner.split(train_df, train_df["yield_t_ha"], train_df["district"].astype(str).to_numpy())
    )
    fit_df = train_df.iloc[fit_pos].reset_index(drop=True)
    cal_df = train_df.iloc[cal_pos].reset_index(drop=True)
    Xfit, yfit, _, _ = build_features(fit_df, crop_mean, crop_default)
    Xcal, ycal, _, _ = build_features(cal_df, crop_mean, crop_default)

    log.info("[%s] fit=%d rows (%d districts) | conformal-cal=%d rows (%d districts)",
             split_name, len(fit_df), fit_df["district"].nunique(),
             len(cal_df), cal_df["district"].nunique())

    kind, model = fit_model(Xfit, yfit, seed)
    resid = np.abs(ycal - predict(model, Xcal))
    half = conformal_half_width(resid, alpha)

    pred = predict(model, Xte)
    lo, hi = pred - half, pred + half
    from app.ml.eval.metrics import interval_coverage

    metrics = regression_metrics(yte, pred)
    metrics["interval_coverage"] = round(interval_coverage(yte, lo, hi), 4)
    metrics["interval_half_width"] = round(half, 4)
    metrics["nominal_coverage"] = round(1 - alpha, 4)
    metrics["split"] = split_name
    metrics["n_train"] = len(train_df)
    metrics["n_test"] = len(test_df)
    metrics["n_train_districts"] = int(train_df["district"].nunique())
    metrics["n_test_districts"] = int(test_df["district"].nunique())

    # Per-crop performance on the test fold.
    per_crop = {}
    test_crop = test_df["crop"].to_numpy()
    for crop in pd_unique(test_crop):
        m = test_crop == crop
        if m.sum() < 15:
            continue
        per_crop[crop] = {
            "n": int(m.sum()),
            "mae": round(float(np.abs(yte[m] - pred[m]).mean()), 4),
            "bias": round(float((pred[m] - yte[m]).mean()), 4),
        }
    metrics["per_crop"] = dict(sorted(per_crop.items(), key=lambda kv: -kv[1]["n"])[:15])

    log.info("[%s] %s", split_name, json.dumps({k: v for k, v in metrics.items() if k != "per_crop"}, indent=2))
    return {"metrics": metrics, "model": model, "kind": kind, "columns": cols,
            "residuals": resid.tolist(), "half_width": half,
            "crop_mean": crop_mean, "crop_mean_default": crop_default}


def pd_unique(arr):
    import pandas as pd

    return list(pd.unique(pd.Series(arr).dropna()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/yield/dataset.csv")
    ap.add_argument("--version", default="v1.0.0")
    ap.add_argument("--alpha", type=float, default=0.15,
                    help="conformal miscoverage (1-alpha = nominal coverage)")
    ap.add_argument("--results", default="../results/yield_v1.0.0.json")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-5.5s %(message)s")

    path = Path(args.data)
    if not path.exists():
        raise SystemExit(f"dataset not found: {path}")
    df = load_dataset(path)
    log.info("dataset: %d rows, %d districts, %d crops, years %d-%d",
             len(df), df["district"].nunique(), df["crop"].nunique(),
             df["crop_year"].min(), df["crop_year"].max())

    # ---------------- primary split: grouped by district ----------------
    grouped = evaluate(df, "grouped_by_district", alpha=args.alpha)

    # ---------------- secondary split: temporal backtest ----------------
    # Reported alongside, but NOT the headline number: it measures the effect
    # of time, not of geography.
    years = sorted(df["crop_year"].unique())
    holdout = years[-3:]
    temporal_df = df[~df["crop_year"].isin(holdout)]
    temporal_test = df[df["crop_year"].isin(holdout)]
    from sklearn.model_selection import GroupShuffleSplit

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr_idx, _ = next(gss.split(temporal_df, temporal_df["yield_t_ha"],
                               temporal_df["district"].astype(str).to_numpy()))
    temporal_df = temporal_df.iloc[tr_idx].reset_index(drop=True)
    temporal_test = temporal_test.reset_index(drop=True)

    t_crop_mean, t_crop_default = crop_target_encoding(temporal_df)
    Xtr, ytr, cols, _ = build_features(temporal_df, t_crop_mean, t_crop_default)
    Xte, yte, _, _ = build_features(temporal_test, t_crop_mean, t_crop_default)
    inner = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=49)
    fit_pos, cal_pos = next(
        inner.split(temporal_df, temporal_df["yield_t_ha"],
                    temporal_df["district"].astype(str).to_numpy())
    )
    Xfit, yfit, _, _ = build_features(temporal_df.iloc[fit_pos].reset_index(drop=True),
                                      t_crop_mean, t_crop_default)
    Xcal, ycal, _, _ = build_features(temporal_df.iloc[cal_pos].reset_index(drop=True),
                                      t_crop_mean, t_crop_default)
    kind, model = fit_model(Xfit, yfit)
    resid = np.abs(ycal - predict(model, Xcal))
    half = conformal_half_width(resid, args.alpha)
    pred = predict(model, Xte)
    from app.ml.eval.metrics import interval_coverage, regression_metrics

    temporal = regression_metrics(yte, pred)
    temporal["interval_coverage"] = round(interval_coverage(yte, pred - half, pred + half), 4)
    temporal["split"] = f"temporal_holdout_{holdout[0]}-{holdout[-1]}"
    temporal["n_test"] = len(temporal_test)
    log.info("[temporal] %s", json.dumps(temporal, indent=2))

    # ---------------- feature importance ----------------
    importance = {}
    if kind == "lgbm":
        booster = model.booster_
        for feat, imp in zip(cols, booster.feature_importance(importance_type="gain"), strict=False):
            importance[feat] = round(float(imp), 3)
    importance = dict(sorted(importance.items(), key=lambda kv: -kv[1])[:20])

    # ---------------- persist ----------------
    # The *fitted estimator* is what must be served. The JSON sidecar holds
    # metadata (metrics, conformal residuals, feature order) - it is not a
    # model. Persisting only feature-importance gains and then treating them
    # as regression coefficients (the old behaviour) would have shipped a
    # completely different, meaningless "model" to the API.
    kind = grouped["kind"]
    estimator = grouped["model"]
    payload = {
        "kind": kind,
        "weights": importance,
        "intercept": 0.0,
        "alpha": args.alpha,
        "conformal_half_width": grouped["half_width"],
        "calib_residuals": grouped["residuals"][:5000],
        "feature_order": grouped["columns"],
        "crop_mean_yield": grouped["crop_mean"],
        "crop_mean_yield_default": grouped["crop_mean_default"],
        "metrics": grouped["metrics"],
        "trained_on": {
            "rows": int(len(df)),
            "districts": int(df["district"].nunique()),
            "crops": int(df["crop"].nunique()),
            "crop_years": [int(df["crop_year"].min()), int(df["crop_year"].max())],
        },
    }
    from app.ml.registry import registry

    registry.save_artifact("yield_lgbm", args.version, payload, ".json")
    out_path = registry.save_artifact("yield_lgbm", args.version, estimator, ".joblib")
    registry.register("yield_lgbm", args.version, str(out_path), stage="staging",
                      metrics=grouped["metrics"])

    results = {
        "version": args.version,
        "dataset": {
            "rows": int(len(df)),
            "districts": int(df["district"].nunique()),
            "states": int(df["state"].nunique()),
            "crops": int(df["crop"].nunique()),
            "crop_years": [int(df["crop_year"].min()), int(df["crop_year"].max())],
        },
        "primary_split": {
            "name": "grouped_by_district",
            "why": "A random row split leaks: neighbouring districts share weather "
                   "and soil, so held-out rows are near-duplicates of training rows. "
                   "Grouping by district measures generalisation to unseen geography.",
            "metrics": grouped["metrics"],
        },
        "secondary_split": {"name": temporal["split"], "metrics": temporal},
        "feature_importance": importance,
        "conformal": {
            "alpha": args.alpha,
            "nominal_coverage": round(1 - args.alpha, 4),
            "half_width": grouped["half_width"],
            "method": "split conformal on absolute residuals, finite-sample correction "
                      "q = ceil((n+1)(1-alpha))/n",
            "guarantee": "marginal coverage under exchangeability of calibration and "
                         "test data; not a per-point guarantee",
        },
        "artifact": str(out_path),
    }
    Path(args.results).parent.mkdir(parents=True, exist_ok=True)
    Path(args.results).write_text(json.dumps(results, indent=2))
    print(json.dumps({"version": args.version, "artifact": str(out_path),
                      "results": args.results,
                      "grouped_mae": grouped["metrics"].get("mae"),
                      "grouped_r2": grouped["metrics"].get("r2"),
                      "coverage": grouped["metrics"].get("interval_coverage")}, indent=2))


if __name__ == "__main__":
    main()
