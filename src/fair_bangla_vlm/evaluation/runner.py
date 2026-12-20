"""Stage 2 Evaluation Runner: Zero-Shot (EN/BN prompts) and Paired Multimodal Linear Probing."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from tqdm import tqdm

from fair_bangla_vlm.evaluation.metrics import (
    evaluate_paired_multilingual_predictions,
    safe_roc_auc,
    select_validation_threshold,
)
from fair_bangla_vlm.evaluation.stats import (
    bootstrap_ci,
    delong_paired_test,
    holm_bonferroni,
    mcnemar_paired_test,
)
from fair_bangla_vlm.models.vlm_wrapper import UnifiedCLIPWrapper


@torch.inference_mode()
def extract_paired_embeddings(
    model: UnifiedCLIPWrapper,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """Extract frozen image, English note, and Bangla note embeddings along with metadata."""
    model.eval()
    img_list, en_list, bn_list = [], [], []
    labels: list[int] = []
    attrs: dict[str, list[str]] = {"race": [], "gender": [], "ethnicity": [], "language": []}

    for batch in tqdm(loader, desc="Extracting embeddings", leave=False):
        pixels = batch["pixel_values"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            img_e, en_e, bn_e, _ = model.forward_paired(pixels, batch["note_en"], batch["note_bn"])
        img_list.append(img_e.float().cpu().numpy())
        en_list.append(en_e.float().cpu().numpy())
        bn_list.append(bn_e.float().cpu().numpy())
        labels.extend(batch["label"].numpy().tolist())
        for k in attrs:
            attrs[k].extend(batch[k])

    return {
        "img_emb": np.concatenate(img_list, axis=0),
        "txt_en_emb": np.concatenate(en_list, axis=0),
        "txt_bn_emb": np.concatenate(bn_list, axis=0),
        "labels": np.asarray(labels, dtype=int),
        "attributes": {k: np.asarray(v) for k, v in attrs.items()},
    }


def _zero_shot_scores_from_embeddings(
    model: UnifiedCLIPWrapper,
    img_emb: np.ndarray,
    txt_emb: np.ndarray,
    prompt_neg: str,
    prompt_pos: str,
    device: torch.device,
    fuse_note_weight: float = 0.0,
) -> np.ndarray:
    """Score zero-shot glaucoma probability from image (or image+note) embeddings."""
    with torch.inference_mode():
        p_emb = model.encode_text([prompt_neg, prompt_pos], device=device, normalize=True).float().cpu().numpy()
        scale = float(model.get_logit_scale().detach().cpu().item())

    if fuse_note_weight > 0.0:
        query = (1.0 - fuse_note_weight) * img_emb + fuse_note_weight * txt_emb
        norms = np.linalg.norm(query, axis=-1, keepdims=True) + 1e-12
        query = query / norms
    else:
        query = img_emb

    logits = scale * (query @ p_emb.T)
    logits = logits - logits.max(axis=-1, keepdims=True)
    probs = np.exp(logits)
    probs = probs / probs.sum(axis=-1, keepdims=True)
    return probs[:, 1]


def evaluate_zero_shot(
    model: UnifiedCLIPWrapper,
    val_pack: dict[str, Any],
    test_pack: dict[str, Any],
    prompts: dict[str, dict[str, str]],
    device: torch.device,
    fuse_note_weight: float = 0.35,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run paired EN vs BN zero-shot evaluation with validation-selected thresholds & statistical tests."""
    val_en = _zero_shot_scores_from_embeddings(
        model, val_pack["img_emb"], val_pack["txt_en_emb"],
        prompts["en"]["negative"], prompts["en"]["positive"], device, fuse_note_weight,
    )
    val_bn = _zero_shot_scores_from_embeddings(
        model, val_pack["img_emb"], val_pack["txt_bn_emb"],
        prompts["bn"]["negative"], prompts["bn"]["positive"], device, fuse_note_weight,
    )
    th_en = select_validation_threshold(val_pack["labels"], val_en)
    th_bn = select_validation_threshold(val_pack["labels"], val_bn)

    test_en = _zero_shot_scores_from_embeddings(
        model, test_pack["img_emb"], test_pack["txt_en_emb"],
        prompts["en"]["negative"], prompts["en"]["positive"], device, fuse_note_weight,
    )
    test_bn = _zero_shot_scores_from_embeddings(
        model, test_pack["img_emb"], test_pack["txt_bn_emb"],
        prompts["bn"]["negative"], prompts["bn"]["positive"], device, fuse_note_weight,
    )

    report = evaluate_paired_multilingual_predictions(
        y_true=test_pack["labels"],
        scores_en=test_en,
        scores_bn=test_bn,
        attributes=test_pack["attributes"],
        threshold_en=th_en,
        threshold_bn=th_bn,
    )
    report["statistics"] = _compute_paired_statistics(
        y_true=test_pack["labels"],
        scores_en=test_en,
        scores_bn=test_bn,
        attributes=test_pack["attributes"],
        th_en=th_en,
        th_bn=th_bn,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    return report


def evaluate_linear_probe(
    train_pack: dict[str, Any],
    val_pack: dict[str, Any],
    test_pack: dict[str, Any],
    c_values: list[float] = (0.01, 0.1, 1.0, 10.0),
    max_iter: int = 1000,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Train paired multimodal linear probe on English notes and evaluate EN vs BN shift."""
    x_tr = np.concatenate([train_pack["img_emb"], train_pack["txt_en_emb"]], axis=-1)
    y_tr = train_pack["labels"]

    x_va_en = np.concatenate([val_pack["img_emb"], val_pack["txt_en_emb"]], axis=-1)
    x_va_bn = np.concatenate([val_pack["img_emb"], val_pack["txt_bn_emb"]], axis=-1)
    y_va = val_pack["labels"]

    x_te_en = np.concatenate([test_pack["img_emb"], test_pack["txt_en_emb"]], axis=-1)
    x_te_bn = np.concatenate([test_pack["img_emb"], test_pack["txt_bn_emb"]], axis=-1)

    scaler = StandardScaler().fit(x_tr)
    x_tr_s = scaler.transform(x_tr)
    x_va_en_s = scaler.transform(x_va_en)
    x_va_bn_s = scaler.transform(x_va_bn)
    x_te_en_s = scaler.transform(x_te_en)
    x_te_bn_s = scaler.transform(x_te_bn)

    best_clf = None
    best_val_auc = -1.0
    best_c = c_values[0]
    for c in c_values:
        clf = LogisticRegression(C=c, max_iter=max_iter, random_state=seed)
        clf.fit(x_tr_s, y_tr)
        val_probs = clf.predict_proba(x_va_en_s)[:, 1]
        auc = safe_roc_auc(y_va, val_probs)
        if np.isfinite(auc) and auc > best_val_auc:
            best_val_auc = auc
            best_clf = clf
            best_c = c

    assert best_clf is not None
    th_en = select_validation_threshold(y_va, best_clf.predict_proba(x_va_en_s)[:, 1])
    th_bn = select_validation_threshold(y_va, best_clf.predict_proba(x_va_bn_s)[:, 1])

    scores_en = best_clf.predict_proba(x_te_en_s)[:, 1]
    scores_bn = best_clf.predict_proba(x_te_bn_s)[:, 1]

    report = evaluate_paired_multilingual_predictions(
        y_true=test_pack["labels"],
        scores_en=scores_en,
        scores_bn=scores_bn,
        attributes=test_pack["attributes"],
        threshold_en=th_en,
        threshold_bn=th_bn,
    )
    report["selected_c"] = best_c
    report["statistics"] = _compute_paired_statistics(
        y_true=test_pack["labels"],
        scores_en=scores_en,
        scores_bn=scores_bn,
        attributes=test_pack["attributes"],
        th_en=th_en,
        th_bn=th_bn,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    return report


def _compute_paired_statistics(
    y_true: np.ndarray,
    scores_en: np.ndarray,
    scores_bn: np.ndarray,
    attributes: dict[str, np.ndarray],
    th_en: float,
    th_bn: float,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    pred_en = (scores_en >= th_en).astype(int)
    pred_bn = (scores_bn >= th_bn).astype(int)

    overall_delong = delong_paired_test(y_true, scores_en, scores_bn)
    overall_mcnemar = mcnemar_paired_test(y_true, pred_en, pred_bn)

    subgroup_pvals: dict[str, float] = {}
    for attr_name, vals in attributes.items():
        for g in sorted(set(map(str, vals))):
            mask = np.asarray([str(v) == g for v in vals])
            res = delong_paired_test(y_true[mask], scores_en[mask], scores_bn[mask])
            subgroup_pvals[f"{attr_name}={g}"] = res["p_value"]

    return {
        "bootstrap_auc_en_95ci": bootstrap_ci(y_true, scores_en, safe_roc_auc, n_bootstrap, 0.05, seed),
        "bootstrap_auc_bn_95ci": bootstrap_ci(y_true, scores_bn, safe_roc_auc, n_bootstrap, 0.05, seed),
        "delong_en_vs_bn": overall_delong,
        "mcnemar_en_vs_bn": overall_mcnemar,
        "subgroup_delong_p_raw": subgroup_pvals,
        "subgroup_delong_p_holm": holm_bonferroni(subgroup_pvals),
    }
