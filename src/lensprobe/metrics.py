from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

BOOTSTRAP_SEED = 20261130
N_BOOTSTRAP = 2000


def _resample_indices(y: np.ndarray, rng: np.random.Generator, n_boot: int):
    n = len(y)
    produced = 0
    attempts = 0
    while produced < n_boot:
        attempts += 1
        if attempts > n_boot * 20:
            raise ValueError("Could not draw bootstrap samples containing both classes.")
        idx = rng.integers(0, n, size=n)
        if y[idx].min() == y[idx].max():
            continue
        produced += 1
        yield idx


def auroc_ci(
    y: np.ndarray, risk: np.ndarray, *, n_boot: int = N_BOOTSTRAP, alpha: float = 0.05, seed: int = BOOTSTRAP_SEED
) -> dict[str, float]:
    """AUROC with a percentile bootstrap confidence interval over examples."""
    y = np.asarray(y, dtype=int)
    risk = np.asarray(risk, dtype=float)
    point = float(roc_auc_score(y, risk))
    rng = np.random.default_rng(seed)
    boots = np.array([roc_auc_score(y[idx], risk[idx]) for idx in _resample_indices(y, rng, n_boot)])
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return {"auroc": point, "ci_low": float(lo), "ci_high": float(hi), "n": int(len(y)), "n_boot": int(n_boot)}


def paired_auroc_difference(
    y: np.ndarray, risk_a: np.ndarray, risk_b: np.ndarray, *, n_boot: int = N_BOOTSTRAP, alpha: float = 0.05,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float]:
    a = np.asarray(risk_a, dtype=float)
    b = np.asarray(risk_b, dtype=float)
    point = float(roc_auc_score(y, a) - roc_auc_score(y, b))
    rng = np.random.default_rng(seed)
    diffs = np.array(
        [roc_auc_score(y[idx], a[idx]) - roc_auc_score(y[idx], b[idx]) for idx in _resample_indices(y, rng, n_boot)]
    )
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {"difference": point, "ci_low": float(lo), "ci_high": float(hi), "p_two_sided": float(min(1.0, p))}


def risk_coverage(y: np.ndarray, risk: np.ndarray) -> dict[str, Any]:
    y = np.asarray(y, dtype=float)
    risk = np.asarray(risk, dtype=float)
    n = len(y)
    order = np.argsort(risk, kind="stable")
    sorted_risk = risk[order]
    sorted_y = y[order]
    smoothed = sorted_y.copy()
    start = 0
    while start < n:
        end = start
        while end + 1 < n and sorted_risk[end + 1] == sorted_risk[start]:
            end += 1
        smoothed[start : end + 1] = sorted_y[start : end + 1].mean()
        start = end + 1
    cumulative_errors = np.cumsum(smoothed)
    k = np.arange(1, n + 1)
    coverage = k / n
    selective_error = cumulative_errors / k
    return {
        "coverage": coverage,
        "selective_error": selective_error,
        "aurc": float(selective_error.mean()),
        "base_error": float(y.mean()),
    }


def error_at_coverage(curve: dict[str, Any], target: float) -> float:
    coverage = curve["coverage"]
    mask = coverage <= target + 1e-12
    if not mask.any():
        return float("nan")
    return float(curve["selective_error"][mask][-1])
