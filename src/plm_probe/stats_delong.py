"""Exact analytical paired DeLong test for correlated ROC-AUC comparison.

References
----------
- DeLong ER, DeLong DM, Clarke-Pearson DL. Comparing the areas under two or more
  correlated receiver operating characteristic curves: a nonparametric approach.
  Biometrics. 1988;44(3):837-845. doi:10.2307/2531595
- Sun X, Xu W. Fast implementation of DeLong's algorithm for comparing the areas
  under correlated receiver operating characteristic curves. IEEE Signal Process Lett.
  2014;21(11):1389-1393.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def _compute_midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    sorted_x = x[order]
    n = len(x)
    midranks = np.zeros(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        midranks[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    out = np.empty(n, dtype=np.float64)
    out[order] = midranks
    return out


def _fast_delong(preds_sorted_transposed: np.ndarray, n_pos: int) -> tuple[np.ndarray, np.ndarray]:
    n_neg = preds_sorted_transposed.shape[1] - n_pos
    pos = preds_sorted_transposed[:, :n_pos]
    neg = preds_sorted_transposed[:, n_pos:]
    k = preds_sorted_transposed.shape[0]

    tx = np.empty((k, n_pos), dtype=np.float64)
    ty = np.empty((k, n_neg), dtype=np.float64)
    tz = np.empty((k, n_pos + n_neg), dtype=np.float64)
    for r in range(k):
        tx[r, :] = _compute_midrank(pos[r, :])
        ty[r, :] = _compute_midrank(neg[r, :])
        tz[r, :] = _compute_midrank(preds_sorted_transposed[r, :])

    aucs = tz[:, :n_pos].sum(axis=1) / (n_pos * n_neg) - (n_pos + 1.0) / (2.0 * n_neg)
    v01 = (tz[:, :n_pos] - tx) / n_neg
    v10 = 1.0 - (tz[:, n_pos:] - ty) / n_pos
    sx = np.cov(v01)
    sy = np.cov(v10)
    cov = sx / n_pos + sy / n_neg
    return aucs, cov


def delong_paired_test(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
) -> dict[str, float]:
    """Compute paired DeLong ROC-AUC difference, z-score, and exact two-sided p-value."""
    yt = np.asarray(y_true, dtype=int)
    sa = np.asarray(scores_a, dtype=np.float64)
    sb = np.asarray(scores_b, dtype=np.float64)
    if yt.ndim != 1 or len(yt) != len(sa) or len(yt) != len(sb):
        raise ValueError("y_true, scores_a, and scores_b must be 1D arrays of equal length.")

    n_pos = int((yt == 1).sum())
    n_neg = int((yt == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Both positive and negative classes must be present for DeLong test.")

    if np.allclose(sa, sb, rtol=1e-12, atol=1e-15):
        order = np.argsort(-yt)
        preds = np.vstack([sa[order], sb[order]])
        aucs, _ = _fast_delong(preds, n_pos)
        return {
            "auc_a": float(aucs[0]),
            "auc_b": float(aucs[1]),
            "delta_auc": 0.0,
            "z_score": 0.0,
            "p_value": 1.0,
        }

    order = np.argsort(-yt)
    preds = np.vstack([sa[order], sb[order]])
    aucs, cov = _fast_delong(preds, n_pos)
    diff = float(aucs[0] - aucs[1])
    var = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if var <= 0.0:
        return {
            "auc_a": float(aucs[0]),
            "auc_b": float(aucs[1]),
            "delta_auc": diff,
            "z_score": 0.0 if abs(diff) < 1e-15 else float(np.sign(diff) * np.inf),
            "p_value": 1.0 if abs(diff) < 1e-15 else 0.0,
        }
    z = diff / np.sqrt(var)
    p = float(2.0 * norm.sf(abs(z)))
    return {
        "auc_a": float(aucs[0]),
        "auc_b": float(aucs[1]),
        "delta_auc": diff,
        "z_score": float(z),
        "p_value": p,
    }
