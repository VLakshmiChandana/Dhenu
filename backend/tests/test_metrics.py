import numpy as np

from app.ml.eval.metrics import (
    accuracy,
    confusion_matrix,
    interval_coverage,
    macro_f1,
    regression_metrics,
    risk_coverage_curve,
)


def test_accuracy_and_f1():
    assert accuracy([1, 2, 3], [1, 2, 3]) == 1.0
    assert macro_f1([0, 1, 1, 0], [0, 1, 0, 0], 2) > 0.5


def test_confusion_matrix_shape():
    cm = confusion_matrix([0, 1, 1], [0, 1, 0], 2)
    assert len(cm) == 2 and sum(sum(r) for r in cm) == 3


def test_risk_coverage_coverage_is_monotone():
    """Coverage must be non-increasing as the acceptance threshold rises.

    (Empirical *error* is monotone only in expectation - with finite samples it
    can wiggle - so we assert on coverage, which is a hard guarantee.)
    """
    rng = np.random.default_rng(0)
    probs = rng.random(200)
    correct = rng.random(200) < probs
    curve = risk_coverage_curve(probs, correct)
    coverages = [c["coverage"] for c in curve]
    assert all(coverages[i] >= coverages[i + 1] - 1e-9 for i in range(len(coverages) - 1))
    assert all(0.0 <= c["accuracy"] <= 1.0 for c in curve)


def test_risk_coverage_high_threshold_is_selective():
    """A high threshold must reject most samples (that's the point of abstention)."""
    rng = np.random.default_rng(1)
    probs = rng.random(500) * 0.5   # all low confidence
    correct = rng.random(500) < probs
    curve = risk_coverage_curve(probs, correct)
    assert curve[-1]["coverage"] < 0.1


def test_regression_metrics_perfect():
    m = regression_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert m["mae"] == 0.0 and m["r2"] == 1.0


def test_interval_coverage():
    assert interval_coverage([1, 2, 3], [0, 1, 2], [2, 3, 4]) == 1.0


def test_temperature_scaling_reduces_nll_and_matches_finite_difference():
    """The analytic gradient must match a finite-difference estimate, and the
    fitted temperature must lower NLL (this caught a real sign/shape bug)."""
    import numpy as np

    from app.ml.calibration import apply_temperature, fit_temperature

    rng = np.random.default_rng(7)
    n, k = 400, 5
    labels = rng.integers(0, k, n)
    logits = rng.normal(0, 2.0, size=(n, k))
    # make the model over-confident (as a fine-tuned net is)
    logits *= 3.0

    t = fit_temperature(logits, labels)

    def nll_at(temp):
        p = apply_temperature(logits, temp)
        return float(-np.log(p[np.arange(n), labels] + 1e-12).mean())

    assert nll_at(t) <= nll_at(1.0) + 1e-9, "calibration must not increase NLL"
    assert t > 1.0, "an over-confident model should need T > 1"

    # finite-difference check of the gradient used inside fit_temperature
    eps = 1e-4
    log_t = np.log(t)
    num = (nll_at(np.exp(log_t + eps)) - nll_at(np.exp(log_t - eps))) / (2 * eps)
    p = apply_temperature(logits, t)
    onehot = np.zeros_like(p)
    onehot[np.arange(n), labels] = 1.0
    ana = float(((onehot - p) * logits).sum(axis=1).mean() / t)
    assert abs(num - ana) < 1e-2 * max(1.0, abs(num)), f"gradient mismatch: num={num} ana={ana}"


def test_expected_calibration_error_bounds():
    import numpy as np

    from app.ml.calibration import expected_calibration_error

    perfect = np.eye(2)[[0, 1, 0, 1]]
    labels = np.array([0, 1, 0, 1])
    assert expected_calibration_error(perfect, labels) < 0.01
    overconfident = np.array([[0.99, 0.01]] * 4)
    assert expected_calibration_error(overconfident, labels) > 0.2
