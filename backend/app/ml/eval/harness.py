"""Evaluation harness with a CI gate.

`evaluate_classifier` runs on a golden JSONL set and returns metrics + a
`passed` flag. The GitHub workflow fails the build if the candidate model does
not beat the recorded baseline on macro-F1 *and* ECE - this is how we keep model
regressions out of main, which is a genuine differentiator in interviews.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.ml.calibration import expected_calibration_error
from app.ml.eval.metrics import (
    accuracy,
    confusion_matrix,
    macro_f1,
    per_class_report,
    risk_coverage_curve,
)


@dataclass
class EvalResult:
    metrics: dict[str, Any]
    passed: bool
    failures: list[str]
    artifacts: dict[str, Any]


def load_golden(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    p = Path(path)
    if p.suffix == ".jsonl":
        for line in p.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    else:
        rows = json.loads(p.read_text())
    return rows


def evaluate_classifier(
    golden: list[dict[str, Any]],
    probs: np.ndarray,
    preds: np.ndarray,
    labels: np.ndarray,
    *,
    n_classes: int,
    baseline: dict[str, float] | None = None,
    min_macro_f1: float = 0.70,
    max_ece: float = 0.12,
) -> EvalResult:
    probs = np.asarray(probs, dtype=np.float64)
    preds = np.asarray(preds, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.int64)

    acc = accuracy(labels, preds)
    f1 = macro_f1(labels, preds, n_classes)
    ece = expected_calibration_error(probs, labels)
    correct = (preds == labels).astype(np.float64)
    conf = probs.max(axis=1)

    metrics = {
        "n": int(len(labels)),
        "accuracy": round(acc, 4),
        "macro_f1": round(f1, 4),
        "ece": round(ece, 4),
        "coverage_at_0.55": round(float((conf >= 0.55).mean()), 4),
        "accuracy_at_0.55": round(float(correct[conf >= 0.55].mean()), 4) if (conf >= 0.55).any() else 0.0,
        "risk_coverage": risk_coverage_curve(conf, correct),
        "confusion_matrix": confusion_matrix(labels, preds, n_classes),
    }
    metrics.update(per_class_report(labels, preds, n_classes))

    failures: list[str] = []
    if f1 < min_macro_f1:
        failures.append(f"macro_f1 {f1:.4f} < threshold {min_macro_f1}")
    if ece > max_ece:
        failures.append(f"ece {ece:.4f} > threshold {max_ece}")
    if baseline:
        if f1 < baseline.get("macro_f1", 0):
            failures.append(f"macro_f1 regressed vs baseline {baseline['macro_f1']:.4f}")
        if ece > baseline.get("ece", 1):
            failures.append(f"ece regressed vs baseline {baseline['ece']:.4f}")

    return EvalResult(metrics=metrics, passed=not failures, failures=failures, artifacts={})


def evaluate_retrieval(golden: list[dict[str, Any]], runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Recall@k / MRR / nDCG over a golden query->relevant-chunk-id set."""
    k = 5
    recalls, mrrs, ndcgs = [], [], []
    for row, run in zip(golden, runs, strict=False):
        relevant = set(row.get("relevant_chunk_ids", []))
        retrieved = [c["chunk_id"] for c in run.get("citations", [])][:k]
        hits = len(set(retrieved) & relevant)
        recalls.append(hits / max(len(relevant), 1))
        rr = 0.0
        for i, cid in enumerate(retrieved):
            if cid in relevant:
                rr = 1 / (i + 1)
                break
        mrrs.append(rr)
        dcg = sum(1 / np.log2(i + 2) for i, cid in enumerate(retrieved) if cid in relevant)
        ideal = sum(1 / np.log2(i + 2) for i in range(min(len(relevant), k)))
        ndcgs.append(dcg / ideal if ideal else 0.0)
    return {
        "recall@5": round(float(np.mean(recalls)) if recalls else 0.0, 4),
        "mrr@5": round(float(np.mean(mrrs)) if mrrs else 0.0, 4),
        "ndcg@5": round(float(np.mean(ndcgs)) if ndcgs else 0.0, 4),
        "n_queries": len(golden),
    }
