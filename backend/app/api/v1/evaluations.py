"""Evaluation results.

Every metric the platform reports is produced by a script and written to
`results/<name>.json`. This endpoint serves those files so the application
shows the *measured* numbers rather than numbers typed into a component.

The directory is read-only from the API's point of view - the API never
writes an evaluation result.
"""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException, status

from app.api.deps import OfficerUser
from app.core.config import settings

router = APIRouter(prefix="/evaluations", tags=["evaluations"])


def _results_dir() -> Path:
    p = Path(settings.results_dir)
    return p if p.is_absolute() else Path(settings.root_dir) / p


@router.get("")
async def list_evaluations(user: OfficerUser) -> dict:
    """Every evaluation artefact on disk, with its headline metrics."""
    directory = _results_dir()
    if not directory.exists():
        return {"results": [], "dir": str(directory)}

    out: list[dict] = []
    for path in sorted(directory.glob("*.json")):
        try:
            payload = json.loads(path.read_text())
        except Exception:
            continue
        if not isinstance(payload, dict):
            continue
        out.append({
            "file": path.name,
            "version": payload.get("version"),
            "dataset": payload.get("dataset"),
            "headline": _headline(path.name, payload),
            "payload": payload,
        })
    return {"results": out, "dir": str(directory)}


def _headline(filename: str, payload: dict) -> dict:
    """Pull the few numbers worth showing at a glance."""
    out: dict = {}

    # Disease classifier artefact (results/disease_<version>.json): the metrics
    # live under a "metrics" key alongside the model/dataset metadata.
    metrics = payload.get("metrics")
    if isinstance(metrics, dict) and "macro_f1" in metrics:
        out["kind"] = "disease"
        out["model"] = payload.get("model")
        out["version"] = payload.get("version")
        out["macro_f1"] = metrics.get("macro_f1")
        out["accuracy"] = metrics.get("accuracy")
        out["ece"] = metrics.get("ece")
        out["ece_before_calibration"] = metrics.get("ece_before_calibration")
        out["temperature"] = metrics.get("temperature")
        out["coverage_at_0.55"] = metrics.get("coverage_at_0.55")
        out["accuracy_at_0.55"] = metrics.get("accuracy_at_0.55")
        out["n"] = metrics.get("n")
        return out

    # Flat form (some scripts write the metrics at the top level).
    if "macro_f1" in payload:
        out["kind"] = "disease"
        out["macro_f1"] = payload.get("macro_f1")
        out["accuracy"] = payload.get("accuracy")
        out["ece"] = payload.get("ece")
        out["ece_before_calibration"] = payload.get("ece_before_calibration")
        out["temperature"] = payload.get("temperature")
        out["coverage_at_0.55"] = payload.get("coverage_at_0.55")
        out["accuracy_at_0.55"] = payload.get("accuracy_at_0.55")
        return out

    # Retrieval metrics (results/retrieval_metrics.json).
    if "hit@1" in payload and "mrr@5" in payload:
        out["kind"] = "retrieval"
        out["hit@1"] = payload.get("hit@1")
        out["hit@5"] = payload.get("hit@5")
        out["mrr@5"] = payload.get("mrr@5")
        out["ndcg@5"] = payload.get("ndcg@5")
        out["n_queries"] = payload.get("n_queries")
        abl = payload.get("ablations") or {}
        for name, metrics_abl in abl.items():
            if isinstance(metrics_abl, dict) and "mrr@5" in metrics_abl:
                out[f"ablation_{name}_mrr"] = metrics_abl.get("mrr@5")
        return out

    if "selected" in payload:
        out["kind"] = "retrieval_comparison"
        sel = payload["selected"]
        final = sel.get("final_metrics", {})
        golden = final.get("golden", {})
        para = final.get("paraphrase", {})
        out["encoder"] = sel.get("encoder")
        out["lexical_weight"] = sel.get("lexical_weight")
        out["dense_weight"] = sel.get("dense_weight")
        out["golden_hit@1"] = golden.get("hit@1")
        out["golden_hit@5"] = golden.get("hit@5")
        out["golden_mrr@5"] = golden.get("mrr@5")
        out["golden_ndcg@5"] = golden.get("ndcg@5")
        out["paraphrase_mrr@5"] = para.get("mrr@5")
        out["ablation_lexical_mrr"] = final.get("lexical_only", {}).get("mrr@5")
        out["ablation_dense_mrr"] = final.get("dense_only", {}).get("mrr@5")
        return out

    if "primary_split" in payload:
        out["kind"] = "yield"
        prim = payload["primary_split"].get("metrics", {})
        out["split"] = payload["primary_split"].get("name")
        out["mae"] = prim.get("mae")
        out["rmse"] = prim.get("rmse")
        out["r2"] = prim.get("r2")
        out["interval_coverage"] = prim.get("interval_coverage")
        out["nominal_coverage"] = prim.get("nominal_coverage")
        return out

    return out


@router.get("/{name}")
async def get_evaluation(name: str, user: OfficerUser) -> dict:
    directory = _results_dir()
    path = directory / f"{name}.json"
    if not path.exists() or not path.is_file():
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"no evaluation named {name!r}")
    return json.loads(path.read_text())
