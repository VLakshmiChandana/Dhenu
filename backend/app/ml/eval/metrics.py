"""Evaluation metrics: classification, calibration, abstention, regression."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    return float((yt == yp).mean()) if len(yt) else 0.0


def macro_f1(y_true: Sequence[int], y_pred: Sequence[int], n_classes: int) -> float:
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    f1s = []
    for c in range(n_classes):
        tp = float(((yt == c) & (yp == c)).sum())
        fp = float(((yt != c) & (yp == c)).sum())
        fn = float(((yt == c) & (yp != c)).sum())
        if tp + fn == 0:
            continue
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn)
        f1s.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


def per_class_report(y_true: Sequence[int], y_pred: Sequence[int], n_classes: int) -> dict[str, Any]:
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    rows = []
    for c in range(n_classes):
        tp = float(((yt == c) & (yp == c)).sum())
        fp = float(((yt != c) & (yp == c)).sum())
        fn = float(((yt == c) & (yp != c)).sum())
        support = int(tp + fn)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append(
            {"class_id": c, "precision": round(precision, 4), "recall": round(recall, 4),
             "f1": round(f1, 4), "support": support}
        )
    return {"per_class": rows}


def confusion_matrix(y_true: Sequence[int], y_pred: Sequence[int], n_classes: int) -> list[list[int]]:
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(yt, yp, strict=False):
        cm[t, p] += 1
    return cm.tolist()


def risk_coverage_curve(
    probs: Sequence[float], correct: Sequence[bool], thresholds: Sequence[float] | None = None
) -> list[dict[str, float]]:
    """Selective prediction: as we accept more samples, error goes up.

    This is the metric that matters for the human-in-the-loop design: we want a
    curve where we can cover 70% of traffic at <5% error.
    """
    p = np.asarray(probs, dtype=np.float64)
    c = np.asarray(correct, dtype=np.float64)
    thresholds = thresholds if thresholds is not None else np.linspace(0.1, 0.95, 18)
    out = []
    for t in thresholds:
        mask = p >= t
        if mask.sum() == 0:
            out.append({"threshold": round(float(t), 3), "coverage": 0.0, "accuracy": 1.0, "error": 0.0})
            continue
        acc = float(c[mask].mean())
        out.append({
            "threshold": round(float(t), 3),
            "coverage": round(float(mask.mean()), 4),
            "accuracy": round(acc, 4),
            "error": round(1 - acc, 4),
        })
    return out


def regression_metrics(y_true: Sequence[float], y_pred: Sequence[float]) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if len(yt) == 0:
        return {"mae": 0.0, "rmse": 0.0, "r2": 0.0, "mape": 0.0, "bias": 0.0}
    err = yp - yt
    mape = np.mean(np.abs(err / np.where(np.abs(yt) < 1e-6, 1e-6, yt))) * 100
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    return {
        "mae": round(float(np.mean(np.abs(err))), 4),
        "rmse": round(float(np.sqrt(np.mean(err ** 2))), 4),
        "r2": round(1 - ss_res / ss_tot, 4) if ss_tot else 0.0,
        "mape": round(float(mape), 3),
        "bias": round(float(np.mean(err)), 4),
    }


def interval_coverage(y_true: Sequence[float], lo: Sequence[float], hi: Sequence[float]) -> float:
    yt, lower, upper = np.asarray(y_true), np.asarray(lo), np.asarray(hi)
    return float(((yt >= lower) & (yt <= upper)).mean()) if len(yt) else 0.0
