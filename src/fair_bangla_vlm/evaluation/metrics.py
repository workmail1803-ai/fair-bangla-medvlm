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


def compute_missed_per_1000(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute clinical harm metrics: missed glaucoma cases per 1,000 screened and per 1,000 true positives (P1-T11)."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    n_total = len(y_true)
    positives = (y_true == 1)
    n_pos = int(positives.sum())
    fn = int(((y_pred == 0) & positives).sum())
    per_1000_screened = (1000.0 * fn / n_total) if n_total > 0 else float("nan")
    per_1000_pos = (1000.0 * fn / n_pos) if n_pos > 0 else float("nan")
    return {
        "fn_count": fn,
        "n_screened": n_total,
        "n_positives": n_pos,
        "missed_per_1000_screened": round(per_1000_screened, 2) if np.isfinite(per_1000_screened) else float("nan"),
        "missed_per_1000_positives": round(per_1000_pos, 2) if np.isfinite(per_1000_pos) else float("nan"),
    }


def compute_clfr(
    pred_ref: np.ndarray,
    pred_cond: np.ndarray,
    y_true: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute Cross-Lingual Flip Rate (CLFR = P(y_hat_cond != y_hat_ref)) and directional flips (P1-T11)."""
    p_ref = np.asarray(pred_ref, dtype=int)
    p_cond = np.asarray(pred_cond, dtype=int)
    n = len(p_ref)
    if n == 0:
        return {
            "clfr": float("nan"),
            "pos_to_neg_flip_rate": float("nan"),
            "neg_to_pos_flip_rate": float("nan"),
            "harmful_fn_flip_rate": float("nan"),
        }
    flips = (p_ref != p_cond)
    pos_to_neg = (p_ref == 1) & (p_cond == 0)
    neg_to_pos = (p_ref == 0) & (p_cond == 1)
    out = {
        "clfr": round(float(flips.mean()), 4),
        "pos_to_neg_flip_rate": round(float(pos_to_neg.mean()), 4),
        "neg_to_pos_flip_rate": round(float(neg_to_pos.mean()), 4),
    }
    if y_true is not None:
        yt = np.asarray(y_true, dtype=int)
        pos_mask = (yt == 1)
        if int(pos_mask.sum()) > 0:
            # Fraction of true glaucoma cases detected in EN but missed in condition c
            harmful = (pos_to_neg & pos_mask).sum() / pos_mask.sum()
            out["harmful_fn_flip_rate"] = round(float(harmful), 4)
        else:
            out["harmful_fn_flip_rate"] = float("nan")
    return out


def compute_group_fairness_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    groups: np.ndarray,
    threshold: float = 0.5,
    low_n_positive_cutoff: int = 50,
) -> dict[str, Any]:
    """Compute AUC, ES-AUC, DPD, DEOdds, Sensitivity, group FNR, and missed-per-1000 for one attribute."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = (y_score >= threshold).astype(int)
    groups_str = np.asarray([str(x) for x in groups])

    overall_auc = safe_roc_auc(y_true, y_score)
    overall_fnr = compute_fnr(y_true, y_pred)
    overall_missed = compute_missed_per_1000(y_true, y_pred)
    sensitivity = (1.0 - overall_fnr) if np.isfinite(overall_fnr) else float("nan")
    es_auc, group_aucs = compute_equity_scaled_auc(y_true, y_score, groups_str)

    pos_rates: list[float] = []
    tprs: list[float] = []
    fprs: list[float] = []
    group_fnrs: dict[str, float] = {}
    group_missed_per_1000: dict[str, float] = {}
    group_counts: dict[str, int] = {}
    group_positives: dict[str, int] = {}
    low_n_flags: dict[str, bool] = {}

    for g in sorted(set(groups_str)):
        mask = groups_str == g
        n_g = int(mask.sum())
        group_counts[g] = n_g
        if n_g == 0:
            continue
        pos_rates.append(float(y_pred[mask].mean()))
        fnr_g = compute_fnr(y_true[mask], y_pred[mask])
        fpr_g = compute_fpr(y_true[mask], y_pred[mask])
        missed_g = compute_missed_per_1000(y_true[mask], y_pred[mask])
        group_fnrs[g] = round(fnr_g, 4) if np.isfinite(fnr_g) else float("nan")
        group_missed_per_1000[g] = missed_g["missed_per_1000_screened"]
        group_positives[g] = missed_g["n_positives"]
        low_n_flags[g] = missed_g["n_positives"] < low_n_positive_cutoff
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
        "missed_per_1000_screened": overall_missed["missed_per_1000_screened"],
        "missed_per_1000_positives": overall_missed["missed_per_1000_positives"],
        "dpd": round(dpd, 4),
        "deodds": round(deodds, 4),
        "group_auc": group_aucs,
        "group_fnr": group_fnrs,
        "group_missed_per_1000_screened": group_missed_per_1000,
        "group_counts": group_counts,
        "group_positives": group_positives,
        "low_n_flags": low_n_flags,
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
    clfr_overall = compute_clfr(pred_en, pred_bn, y_true=y_true)
    missed_en = compute_missed_per_1000(y_true, pred_en)
    missed_bn = compute_missed_per_1000(y_true, pred_bn)
    kappa = (
        float(cohen_kappa_score(pred_en, pred_bn))
        if len(np.unique(pred_en)) > 1 or len(np.unique(pred_bn)) > 1
        else 1.0
    )

    # Mean ES-AUC across all demographic attributes + note_language (legacy summary field)
    all_es_aucs = [note_language_metrics["es_auc"]]
    for d in (en_by_attr, bn_by_attr):
        for m in d.values():
            if np.isfinite(m["es_auc"]):
                all_es_aucs.append(m["es_auc"])
    mean_es_auc = float(np.nanmean(all_es_aucs)) if all_es_aucs else float("nan")

    clfr_by_attr: dict[str, dict[str, dict[str, float]]] = {}
    for attr, vals in attributes.items():
        vals_str = np.asarray([str(x) for x in vals])
        clfr_by_attr[attr] = {
            g: compute_clfr(pred_en[vals_str == g], pred_bn[vals_str == g], y_true=y_true[vals_str == g])
            for g in sorted(set(vals_str))
        }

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
            "clfr_bn_vs_en": clfr_overall["clfr"],
            "harmful_fn_flip_rate_bn_vs_en": clfr_overall["harmful_fn_flip_rate"],
            "missed_per_1000_screened_en": missed_en["missed_per_1000_screened"],
            "missed_per_1000_screened_bn": missed_bn["missed_per_1000_screened"],
            "cross_lingual_kappa": round(kappa, 4),
            "threshold_en": round(threshold_en, 4),
            "threshold_bn": round(threshold_bn, 4),
        },
        "note_language": note_language_metrics,
        "english_by_attribute": en_by_attr,
        "bangla_by_attribute": bn_by_attr,
        "clfr_bn_vs_en_by_attribute": clfr_by_attr,
    }


def evaluate_multi_condition_predictions(
    y_true: np.ndarray,
    scores_by_condition: dict[str, np.ndarray],
    thresholds_by_condition: dict[str, float],
    attributes: dict[str, np.ndarray],
    reference_condition: str = "en",
) -> dict[str, Any]:
    """Generalize paired evaluation to N language conditions (e.g., EN, BN, BN-CM, BT-EN) (P1-T11)."""
    if reference_condition not in scores_by_condition:
        raise ValueError(
            f"Reference condition '{reference_condition}' missing from scores_by_condition: {list(scores_by_condition)}"
        )
    y_true = np.asarray(y_true, dtype=int)
    ref_scores = np.asarray(scores_by_condition[reference_condition], dtype=float)
    ref_thresh = float(thresholds_by_condition.get(reference_condition, 0.5))
    ref_pred = (ref_scores >= ref_thresh).astype(int)
    ref_auc = safe_roc_auc(y_true, ref_scores)

    conditions_out: dict[str, Any] = {}
    summary_by_cond: dict[str, dict[str, float]] = {}

    for cond, raw_scores in scores_by_condition.items():
        scores = np.asarray(raw_scores, dtype=float)
        thresh = float(thresholds_by_condition.get(cond, 0.5))
        preds = (scores >= thresh).astype(int)
        auc = safe_roc_auc(y_true, scores)
        missed = compute_missed_per_1000(y_true, preds)
        clfr_all = compute_clfr(ref_pred, preds, y_true=y_true)

        by_attr: dict[str, Any] = {}
        clfr_by_attr: dict[str, dict[str, dict[str, float]]] = {}
        for attr, vals in attributes.items():
            vals_str = np.asarray([str(x) for x in vals])
            by_attr[attr] = compute_group_fairness_metrics(y_true, scores, vals_str, threshold=thresh)
            clfr_by_attr[attr] = {
                g: compute_clfr(ref_pred[vals_str == g], preds[vals_str == g], y_true=y_true[vals_str == g])
                for g in sorted(set(vals_str))
            }

        conditions_out[cond] = {
            "threshold": round(thresh, 4),
            "auc": round(auc, 4) if np.isfinite(auc) else float("nan"),
            "auc_gap_vs_ref": round(ref_auc - auc, 4) if (np.isfinite(ref_auc) and np.isfinite(auc)) else float("nan"),
            "missed_per_1000": missed,
            "clfr_vs_ref": clfr_all,
            "clfr_vs_ref_by_attribute": clfr_by_attr,
            "by_attribute": by_attr,
        }
        summary_by_cond[cond] = {
            "auc": conditions_out[cond]["auc"],
            "auc_gap_vs_ref": conditions_out[cond]["auc_gap_vs_ref"],
            "clfr_vs_ref": clfr_all["clfr"],
            "harmful_fn_flip_rate": clfr_all["harmful_fn_flip_rate"],
            "missed_per_1000_screened": missed["missed_per_1000_screened"],
            "missed_per_1000_positives": missed["missed_per_1000_positives"],
        }

    # Combined multi-condition note_language fairness
    all_y = np.concatenate([y_true for _ in scores_by_condition])
    all_s = np.concatenate([np.asarray(scores_by_condition[c], dtype=float) for c in scores_by_condition])
    all_c = np.concatenate([np.full(len(y_true), c) for c in scores_by_condition])
    mean_thresh = float(np.mean([float(thresholds_by_condition.get(c, 0.5)) for c in scores_by_condition]))
    across_conditions = compute_group_fairness_metrics(all_y, all_s, all_c, threshold=mean_thresh)

    return {
        "reference_condition": reference_condition,
        "conditions_evaluated": list(scores_by_condition.keys()),
        "summary_by_condition": summary_by_cond,
        "across_conditions_fairness": across_conditions,
        "conditions": conditions_out,
    }
