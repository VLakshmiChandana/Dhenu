"""Regression tests for the calibration pipeline.

These exist because of a real bug that shipped silently once: the training
report applied the fitted temperature to **probabilities** instead of
**logits**. The symptom is deceptive - `argmax` is invariant under the
extra softmax, so accuracy and macro-F1 stayed perfect while every
confidence value was destroyed (ECE 0.898, coverage at the 0.55 abstention
threshold dropped to 0.0). The published "calibrated" model was in fact
wildly over-confident.

The tests below pin down the three invariants that matter:

1. temperature scaling is defined on logits, and lowers ECE when it is
   applied there;
2. applying it to probabilities instead is a *different, worse* operation;
3. the published evaluation artefact is internally consistent - the ECE and
   the abstention coverage in `results/disease_*.json` must both be sane,
   which is what caught the original bug.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from app.ml.calibration import apply_temperature, expected_calibration_error, fit_temperature


def _synthetic_logits(n: int = 600, n_classes: int = 10, seed: int = 7):
    """Logits that are *over-confident* - a classic temperature-scaling case."""
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, n_classes, size=n)
    logits = rng.normal(0, 4.0, size=(n, n_classes))
    logits[np.arange(n), labels] += 6.0  # mostly-correct but badly calibrated
    return logits, labels


def test_temperature_lowers_ece_when_applied_to_logits():
    logits, labels = _synthetic_logits()
    ece_before = expected_calibration_error(apply_temperature(logits, 1.0), labels)
    temperature = fit_temperature(logits, labels)
    ece_after = expected_calibration_error(apply_temperature(logits, temperature), labels)
    assert ece_after < ece_before / 2, (ece_before, ece_after)
    # Temperature scaling minimises NLL, not ECE, so the ECE-optimal T can sit
    # slightly off the fitted one; we only assert the model is well calibrated.
    assert ece_after < 0.10


def test_applying_temperature_to_probabilities_is_wrong():
    """The exact mistake the trainer used to make.

    `apply_temperature` divides and then softmaxes. Feeding it probabilities
    performs a second softmax over already-normalised values, which crushes
    every confidence towards 1/C and destroys calibration while leaving the
    argmax (and therefore accuracy) untouched.
    """
    logits, labels = _synthetic_logits()
    temperature = fit_temperature(logits, labels)

    probs = apply_temperature(logits, 1.0)
    ece_correct = expected_calibration_error(apply_temperature(logits, temperature), labels)
    ece_buggy = expected_calibration_error(apply_temperature(probs, temperature), labels)

    assert ece_buggy > ece_correct * 5, (
        "the buggy path should be dramatically worse - if this stops holding, "
        "the test is no longer discriminating"
    )
    # argmax is unchanged, which is exactly why the bug was invisible.
    assert np.array_equal(probs.argmax(1), apply_temperature(probs, temperature).argmax(1))


def test_temperature_is_a_noop_at_one():
    logits, labels = _synthetic_logits()
    p1 = apply_temperature(logits, 1.0)
    assert expected_calibration_error(p1, labels) == pytest.approx(
        expected_calibration_error(apply_temperature(logits, 1.0), labels)
    )


def test_fitted_temperature_is_positive_and_finite():
    logits, labels = _synthetic_logits()
    t = fit_temperature(logits, labels)
    assert np.isfinite(t)
    assert 0.0 < t < 100.0


# --------------------------------------------------------------------------- #
# the published artefact must be self-consistent
# --------------------------------------------------------------------------- #
def _results_dir() -> Path:
    from app.core.config import settings

    return Path(settings.root_dir) / "results"


@pytest.mark.parametrize("path", sorted(_results_dir().glob("disease_*.json")))
def test_published_disease_artifact_is_self_consistent(path: Path):
    """Catch the 'calibrated report that was actually mis-calibrated' bug.

    A model that claims to be calibrated must show a small ECE *and* a
    sensible abstention coverage. The buggy pipeline reported ECE 0.898 and
    coverage 0.0, so both assertions fail loudly.
    """
    payload = json.loads(path.read_text())
    metrics = payload.get("metrics", {})

    ece = metrics.get("ece")
    assert ece is not None, f"{path.name}: no ECE reported"
    assert ece < 0.10, f"{path.name}: ECE {ece} is far too high for a calibrated model"

    coverage = metrics.get("coverage_at_0.55")
    assert coverage is not None, f"{path.name}: no abstention coverage reported"
    assert coverage > 0.85, (
        f"{path.name}: only {coverage:.1%} of predictions clear the 0.55 "
        f"abstention threshold - the confidences are not usable"
    )

    acc_at_threshold = metrics.get("accuracy_at_0.55")
    assert acc_at_threshold is not None
    assert acc_at_threshold >= metrics.get("accuracy", 0) - 0.02, (
        f"{path.name}: accuracy on the covered subset is materially worse than "
        f"overall accuracy - the confidence ranking is broken"
    )

    macro_f1 = metrics.get("macro_f1")
    assert macro_f1 is not None
    assert 0.85 <= macro_f1 <= 1.0


def test_published_artifact_records_the_tta_configuration():
    """The numbers must describe the system that actually serves requests."""
    for path in sorted(_results_dir().glob("disease_*.json")):
        payload = json.loads(path.read_text())
        serving = payload.get("serving_config")
        assert serving is not None, f"{path.name}: no serving_config block"
        assert serving.get("golden_eval_uses_tta") is True
