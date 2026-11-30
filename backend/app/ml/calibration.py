"""Temperature scaling for confidence calibration + expected-calibration-error."""
from __future__ import annotations

import numpy as np


def fit_temperature(logits: np.ndarray, labels: np.ndarray, max_iter: int = 200, lr: float = 0.01) -> float:
    """Minimise NLL over a single temperature parameter (Guo et al., 2017).

    With u = z / T and p = softmax(u):

        NLL  = -1/N * sum_i [ z[i, y_i] / T - logsumexp(z_i / T) ]
        dNLL/dlogT = 1/(N*T) * sum_i (onehot_i - p_i) . z_i

    Derivation: with T = e^u, d(z_k/T)/du = -z_k/T, so
        d/du [ -z_y/T + logsumexp(z/T) ] = z_y/T - (sum_k p_k z_k)/T.
    We descend on logT so the temperature stays positive.
    """
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    log_t = 0.0
    nll_prev = np.inf

    for _ in range(max_iter):
        t = float(np.exp(log_t))
        scaled = logits / t
        scaled -= scaled.max(axis=1, keepdims=True)
        expz = np.exp(scaled)
        probs = expz / expz.sum(axis=1, keepdims=True)

        nll = -np.log(probs[np.arange(len(labels)), labels] + 1e-12).mean()
        onehot = np.zeros_like(probs)
        onehot[np.arange(len(labels)), labels] = 1.0
        grad = ((onehot - probs) * logits).sum(axis=1).mean() / t

        log_t -= lr * grad
        if abs(nll_prev - nll) < 1e-10:
            break
        nll_prev = nll
    return float(np.exp(log_t))


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    scaled = np.asarray(logits, dtype=np.float64) / max(temperature, 1e-6)
    scaled -= scaled.max(axis=1, keepdims=True)
    expz = np.exp(scaled)
    return expz / expz.sum(axis=1, keepdims=True)


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """ECE = sum_b (|B|/N) * |acc(B) - conf(B)|  (Guo et al.)"""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == labels).astype(np.float64)
    n = len(labels)
    ece, bins = 0.0, np.linspace(0.0, 1.0, n_bins + 1)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if mask.sum() == 0:
            continue
        ece += (mask.sum() / n) * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)
