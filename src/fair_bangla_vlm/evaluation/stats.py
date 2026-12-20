"""Statistical analysis suite (Sec. 5.4): Bootstrap 95% CIs, DeLong ROC test, McNemar test, Holm-Bonferroni."""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy import stats


def bootstrap_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Compute percentile bootstrap confidence interval (Efron & Tibshirani [4])."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    point = float(metric_fn(y_true, y_score))
    vals = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        v = float(metric_fn(y_true[idx], y_score[idx]))
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return {"point": point, "ci_low": float("nan"), "ci_high": float("nan")}
    lo = float(np.percentile(vals, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(vals, 100.0 * (1.0 - alpha / 2.0)))
    return {"point": round(point, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4)}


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


def _fast_delong(preds_sorted: np.ndarray, n_pos: int) -> tuple[np.ndarray, np.ndarray]:
    """Fast Sun & Xu (2014) DeLong algorithm for correlated ROC curves."""
    m = n_pos
    n = preds_sorted.shape[1] - m
    pos = preds_sorted[:, :m]
    neg = preds_sorted[:, m:]
    k = preds_sorted.shape[0]

    tx = np.empty((k, m), dtype=np.float64)
    ty = np.empty((k, n), dtype=np.float64)
    tz = np.empty((k, m + n), dtype=np.float64)
    for r in range(k):
        tx[r] = _compute_midrank(pos[r])
        ty[r] = _compute_midrank(neg[r])
        tz[r] = _compute_midrank(preds_sorted[r])

    aucs = (tz[:, :m].sum(axis=1) / m - (m + 1.0) / 2.0) / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01) if m > 1 else np.zeros((k, k))
    sy = np.cov(v10) if n > 1 else np.zeros((k, k))
    delong_cov = sx / m + sy / n
    return aucs, delong_cov


def delong_paired_test(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
) -> dict[str, float]:
    """DeLong test comparing two correlated ROC AUCs (e.g., English vs Bangla on same patients)."""
    y_true = np.asarray(y_true, dtype=int)
    scores_a = np.asarray(scores_a, dtype=np.float64)
    scores_b = np.asarray(scores_b, dtype=np.float64)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    if len(pos_idx) < 2 or len(neg_idx) < 2:
        return {"auc_a": float("nan"), "auc_b": float("nan"), "z_stat": float("nan"), "p_value": float("nan")}

    order = np.concatenate([pos_idx, neg_idx])
    preds = np.vstack([scores_a[order], scores_b[order]])
    aucs, cov = _fast_delong(preds, n_pos=len(pos_idx))
    diff = float(aucs[0] - aucs[1])
    var = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if var <= 1e-15:
        return {
            "auc_a": round(float(aucs[0]), 4),
            "auc_b": round(float(aucs[1]), 4),
            "z_stat": 0.0,
            "p_value": 1.0,
        }
    z = diff / np.sqrt(var)
    p_val = float(2.0 * stats.norm.sf(abs(z)))
    return {
        "auc_a": round(float(aucs[0]), 4),
        "auc_b": round(float(aucs[1]), 4),
        "z_stat": round(float(z), 4),
        "p_value": round(p_val, 6),
    }


def mcnemar_paired_test(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
) -> dict[str, float]:
    """McNemar's test comparing paired binary correctness in English vs Bangla [1]."""
    correct_a = (np.asarray(pred_a) == np.asarray(y_true))
    correct_b = (np.asarray(pred_b) == np.asarray(y_true))
    b = int((correct_a & ~correct_b).sum())  # A right, B wrong
    c = int((~correct_a & correct_b).sum())  # A wrong, B right
    n_disc = b + c
    if n_disc == 0:
        return {"a_only_correct": 0, "b_only_correct": 0, "p_value": 1.0}
    if n_disc < 25:
        # Exact binomial two-sided McNemar test for small discordant counts
        p_val = float(stats.binomtest(min(b, c), n=n_disc, p=0.5).pvalue)
    else:
        chi2 = ((abs(b - c) - 1.0) ** 2) / n_disc
        p_val = float(stats.chi2.sf(chi2, df=1))
    return {
        "a_only_correct": b,
        "b_only_correct": c,
        "p_value": round(p_val, 6),
    }


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    """Apply Holm-Bonferroni step-down p-value correction for multiple group tests [2]."""
    valid_items = [(k, v) for k, v in p_values.items() if np.isfinite(v)]
    m = len(valid_items)
    if m == 0:
        return {k: float("nan") for k in p_values}

    sorted_items = sorted(valid_items, key=lambda kv: kv[1])
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, (key, p) in enumerate(sorted_items):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        adjusted[key] = round(float(running_max), 6)

    for k in p_values:
        if k not in adjusted:
            adjusted[k] = float("nan")
    return adjusted
