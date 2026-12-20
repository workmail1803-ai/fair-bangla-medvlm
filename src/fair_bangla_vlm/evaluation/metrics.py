"""Accuracy, group fairness (ES-AUC, DPD, DEOdds, FNR), and cross-lingual fairness metrics (Table 5.1)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import cohen_kappa_score, roc_auc_score, roc_curve


def safe_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def select_validation_threshold(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Select binary decision threshold strictly on validation split using Youden's J."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if len(np.unique(y_true)) < 2:
        return 0.5
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    j_scores = tpr - fpr
    best_idx = int(np.argmax(j_scores))
    thresh = float(thresholds[best_idx])
    if not np.isfinite(thresh):
        return 0.5
    return thresh


def compute_fnr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    positives = (y_true == 1)
    n_pos = int(positives.sum())
    if n_pos == 0:
        return float("nan")
    fn = int(((y_pred == 0) & positives).sum())
    return float(fn / n_pos)


def compute_fpr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    negatives = (y_true == 0)
    n_neg = int(negatives.sum())
    if n_neg == 0:
        return float("nan")
    fp = int(((y_pred == 1) & negatives).sum())
    return float(fp / n_neg)


def compute_equity_scaled_auc(
    y_true: np.ndarray,
    y_score: np.ndarray,
    groups: np.ndarray,
) -> tuple[float, dict[str, float]]:
    """Compute Equity-Scaled AUC (Eq. 2.1, Luo et al. 2024).

    ES-AUC = AUC / (1 + sum_{a in A} |AUC - AUC_a|)
    """
    overall_auc = safe_roc_auc(y_true, y_score)
    group_aucs: dict[str, float] = {}
    gap_sum = 0.0

    for g in sorted(set(map(str, groups))):
        mask = np.asarray([str(x) == g for x in groups])
        g_auc = safe_roc_auc(y_true[mask], y_score[mask])
        group_aucs[g] = round(g_auc, 4) if np.isfinite(g_auc) else float("nan")
        if np.isfinite(overall_auc) and np.isfinite(g_auc):
            gap_sum += abs(overall_auc - g_auc)

    es_auc = (overall_auc / (1.0 + gap_sum)) if np.isfinite(overall_auc) else float("nan")
    return float(es_auc), group_aucs


def compute_group_fairness_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    groups: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute AUC, ES-AUC, DPD, DEOdds, Sensitivity, and group-wise FNR for one attribute."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = (y_score >= threshold).astype(int)
    groups_str = np.asarray([str(x) for x in groups])

    overall_auc = safe_roc_auc(y_true, y_score)
    overall_fnr = compute_fnr(y_true, y_pred)
    sensitivity = (1.0 - overall_fnr) if np.isfinite(overall_fnr) else float("nan")
    es_auc, group_aucs = compute_equity_scaled_auc(y_true, y_score, groups_str)

    pos_rates: list[float] = []
    tprs: list[float] = []
    fprs: list[float] = []
    group_fnrs: dict[str, float] = {}
    group_counts: dict[str, int] = {}

    for g in sorted(set(groups_str)):
        mask = groups_str == g
        n_g = int(mask.sum())
        group_counts[g] = n_g
        if n_g == 0:
            continue
        pos_rates.append(float(y_pred[mask].mean()))
        fnr_g = compute_fnr(y_true[mask], y_pred[mask])
        fpr_g = compute_fpr(y_true[mask], y_pred[mask])
        group_fnrs[g] = round(fnr_g, 4) if np.isfinite(fnr_g) else float("nan")
        if np.isfinite(fnr_g):
            tprs.append(1.0 - fnr_g)
        if np.isfinite(fpr_g):
            fprs.append(fpr_g)

    dpd = float(max(pos_rates) - min(pos_rates)) if len(pos_rates) >= 2 else 0.0
    tpr_gap = float(max(tprs) - min(tprs)) if len(tprs) >= 2 else 0.0
    fpr_gap = float(max(fprs) - min(fprs)) if len(fprs) >= 2 else 0.0
    deodds = max(tpr_gap, fpr_gap)

    return {
        "auc": round(overall_auc, 4) if np.isfinite(overall_auc) else float("nan"),
        "es_auc": round(es_auc, 4) if np.isfinite(es_auc) else float("nan"),
        "sensitivity": round(sensitivity, 4) if np.isfinite(sensitivity) else float("nan"),
        "fnr": round(overall_fnr, 4) if np.isfinite(overall_fnr) else float("nan"),
        "dpd": round(dpd, 4),
        "deodds": round(deodds, 4),
        "group_auc": group_aucs,
        "group_fnr": group_fnrs,
        "group_counts": group_counts,
    }


def evaluate_paired_multilingual_predictions(
    y_true: np.ndarray,
    scores_en: np.ndarray,
    scores_bn: np.ndarray,
    attributes: dict[str, np.ndarray],
    threshold_en: float = 0.5,
    threshold_bn: float = 0.5,
) -> dict[str, Any]:
    """Full Table 5.1 report for paired English vs Bangla evaluation on the same patients."""
    y_true = np.asarray(y_true, dtype=int)
    scores_en = np.asarray(scores_en, dtype=float)
    scores_bn = np.asarray(scores_bn, dtype=float)
    pred_en = (scores_en >= threshold_en).astype(int)
    pred_bn = (scores_bn >= threshold_bn).astype(int)

    en_by_attr = {
        attr: compute_group_fairness_metrics(y_true, scores_en, vals, threshold=threshold_en)
        for attr, vals in attributes.items()
    }
    bn_by_attr = {
        attr: compute_group_fairness_metrics(y_true, scores_bn, vals, threshold=threshold_bn)
        for attr, vals in attributes.items()
    }

    # Combined paired note_language fairness (every patient evaluated in both EN and BN)
    y_both = np.concatenate([y_true, y_true])
    scores_both = np.concatenate([scores_en, scores_bn])
    lang_groups = np.array(["en"] * len(y_true) + ["bn"] * len(y_true))
    combined_thresh = 0.5 * (threshold_en + threshold_bn)
    note_language_metrics = compute_group_fairness_metrics(
        y_both,
        scores_both,
        lang_groups,
        threshold=combined_thresh,
    )

    auc_en = safe_roc_auc(y_true, scores_en)
    auc_bn = safe_roc_auc(y_true, scores_bn)
    agreement = float((pred_en == pred_bn).mean())
    kappa = (
        float(cohen_kappa_score(pred_en, pred_bn))
        if len(np.unique(pred_en)) > 1 or len(np.unique(pred_bn)) > 1
        else 1.0
    )

    # Mean ES-AUC across all demographic attributes + note_language (for validation selection)
    all_es_aucs = [note_language_metrics["es_auc"]]
    for d in (en_by_attr, bn_by_attr):
        for m in d.values():
            if np.isfinite(m["es_auc"]):
                all_es_aucs.append(m["es_auc"])
    mean_es_auc = float(np.nanmean(all_es_aucs)) if all_es_aucs else float("nan")

    return {
        "summary": {
            "auc_en": round(auc_en, 4) if np.isfinite(auc_en) else float("nan"),
            "auc_bn": round(auc_bn, 4) if np.isfinite(auc_bn) else float("nan"),
            "auc_gap_en_minus_bn": round(auc_en - auc_bn, 4)
            if np.isfinite(auc_en) and np.isfinite(auc_bn)
            else float("nan"),
            "note_language_es_auc": note_language_metrics["es_auc"],
            "mean_es_auc": round(mean_es_auc, 4) if np.isfinite(mean_es_auc) else float("nan"),
            "cross_lingual_agreement": round(agreement, 4),
            "cross_lingual_kappa": round(kappa, 4),
            "threshold_en": round(threshold_en, 4),
            "threshold_bn": round(threshold_bn, 4),
        },
        "note_language": note_language_metrics,
        "english_by_attribute": en_by_attr,
        "bangla_by_attribute": bn_by_attr,
    }
