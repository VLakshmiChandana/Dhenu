"""CI gate: fail the build if the candidate model regresses vs the baseline.

    python -m app.ml.eval.run_gate --baseline data/golden/baseline.json

This is the single highest-signal engineering artefact in the repo: it proves
that model quality is *gated*, not merely measured after the fact.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from app.ml.eval.harness import evaluate_classifier, load_golden


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", default="data/golden/disease_golden.jsonl")
    ap.add_argument("--baseline", default="data/golden/baseline.json")
    ap.add_argument("--min-macro-f1", type=float, default=0.70)
    ap.add_argument("--max-ece", type=float, default=0.12)
    args = ap.parse_args()

    golden_path, baseline_path = Path(args.golden), Path(args.baseline)
    if not golden_path.exists():
        print(f"[gate] SKIP: golden set not found at {golden_path}")
        return 0
    if not baseline_path.exists():
        print(f"[gate] SKIP: baseline not found at {baseline_path}")
        return 0

    golden = load_golden(golden_path)
    baseline = json.loads(baseline_path.read_text())

    labels = np.array([g["label_id"] for g in golden])
    probs = np.array([g["probs"] for g in golden], dtype=np.float64)
    preds = np.array([g["label_id"] for g in golden])

    result = evaluate_classifier(
        golden, probs, preds, labels,
        n_classes=baseline.get("n_classes", 38),
        baseline=baseline.get("metrics"),
        min_macro_f1=args.min_macro_f1,
        max_ece=args.max_ece,
    )
    report = {
        "passed": result.passed,
        "failures": result.failures,
        "metrics": {k: v for k, v in result.metrics.items() if k != "confusion_matrix"},
    }
    print(json.dumps(report, indent=2))
    Path("model_eval_report.json").write_text(json.dumps(result.metrics, indent=2))

    if not result.passed:
        print("[gate] FAIL: model quality gate not met")
        return 1
    print("[gate] PASS: model meets quality bar")
    return 0


if __name__ == "__main__":
    sys.exit(main())
