"""Drift detection: PSI + KS for feature/prediction drift.

PSI (Population Stability Index) is the standard production drift metric:
  PSI < 0.1  stable · 0.1–0.2 moderate · > 0.2 significant drift (alert).
"""

from __future__ import annotations

import numpy as np


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index between a reference and a current sample."""
    expected = np.asarray(expected, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    # Bin edges from the reference distribution's quantiles.
    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(expected, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    e_hist, _ = np.histogram(expected, bins=edges)
    a_hist, _ = np.histogram(actual, bins=edges)
    e_pct = np.clip(e_hist / max(e_hist.sum(), 1), 1e-6, None)
    a_pct = np.clip(a_hist / max(a_hist.sum(), 1), 1e-6, None)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def ks_statistic(expected: np.ndarray, actual: np.ndarray) -> float:
    """Kolmogorov-Smirnov statistic (max CDF gap). Uses scipy if available."""
    try:
        from scipy.stats import ks_2samp

        return float(ks_2samp(expected, actual).statistic)
    except Exception:  # noqa: BLE001 - fallback without scipy
        e = np.sort(expected)
        a = np.sort(actual)
        grid = np.union1d(e, a)
        cdf_e = np.searchsorted(e, grid, side="right") / len(e)
        cdf_a = np.searchsorted(a, grid, side="right") / len(a)
        return float(np.max(np.abs(cdf_e - cdf_a)))


def drift_report(reference: dict[str, np.ndarray], current: dict[str, np.ndarray]) -> dict[str, dict]:
    """Per-feature PSI + KS with an alert flag at PSI > 0.2."""
    report = {}
    for name, ref in reference.items():
        cur = current.get(name)
        if cur is None or len(cur) == 0 or len(ref) == 0:
            continue
        p = psi(ref, cur)
        report[name] = {"psi": p, "ks": ks_statistic(ref, cur), "alert": p > 0.2}
    return report
