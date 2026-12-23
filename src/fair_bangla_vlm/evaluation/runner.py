"""Stage 2/3 Evaluation Runner: Protocols P1 (image+prompt), P2 (image-only probe), P3 (image+note), P4 reserved."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from tqdm import tqdm

from fair_bangla_vlm.evaluation.metrics import (
    evaluate_multi_condition_predictions,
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

PROTOCOL_P1 = "p1_image_prompt"
PROTOCOL_P2 = "p2_image_probe"
PROTOCOL_P3 = "p3_image_note"
PROTOCOL_P4 = "p4_translate_test"
VALID_PROTOCOLS = (PROTOCOL_P1, PROTOCOL_P2, PROTOCOL_P3, PROTOCOL_P4)


def validate_protocol(protocol: str) -> str:
    if protocol not in VALID_PROTOCOLS:
        raise ValueError(f"Unknown protocol '{protocol}'. Expected one of {VALID_PROTOCOLS}.")
    return protocol


def protocol_uses_notes_at_test(protocol: str) -> bool:
    validate_protocol(protocol)
    return protocol in (PROTOCOL_P3, PROTOCOL_P4)


@torch.inference_mode()
def extract_paired_embeddings(
    model: UnifiedCLIPWrapper,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
    include_text: bool = True,
    extra_text_cols: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Extract frozen image embeddings (and optionally paired EN/BN/BN-CM/BT-EN note embeddings) with metadata."""
    model.eval()
    img_list, en_list, bn_list = [], [], []
    extra_lists: dict[str, list[np.ndarray]] = {c: [] for c in extra_text_cols}
    patient_ids: list[str] = []
    labels: list[int] = []
    attrs: dict[str, list[str]] = {"race": [], "gender": [], "ethnicity": [], "language": []}

    for batch in tqdm(loader, desc="Extracting embeddings", leave=False):
        pixels = batch["pixel_values"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            if include_text:
                img_e, en_e, bn_e, _ = model.forward_paired(pixels, batch["note_en"], batch["note_bn"])
            else:
                img_e = model.encode_image(pixels, normalize=True)
                en_e, bn_e = None, None
            for col in extra_text_cols:
                if col in batch:
                    ex_e = model.encode_text(batch[col], device=device, normalize=True)
                    extra_lists[col].append(ex_e.float().cpu().numpy())
        img_list.append(img_e.float().cpu().numpy())
        if en_e is not None and bn_e is not None:
            en_list.append(en_e.float().cpu().numpy())
            bn_list.append(bn_e.float().cpu().numpy())
        patient_ids.extend(list(batch["patient_id"]))
        labels.extend(batch["label"].numpy().tolist())
        for k in attrs:
            attrs[k].extend(batch[k])

    out: dict[str, Any] = {
        "patient_id": np.asarray(patient_ids, dtype=str),
        "img_emb": np.concatenate(img_list, axis=0),
        "labels": np.asarray(labels, dtype=int),
        "attributes": {k: np.asarray(v) for k, v in attrs.items()},
    }
    if en_list and bn_list:
        out["txt_en_emb"] = np.concatenate(en_list, axis=0)
        out["txt_bn_emb"] = np.concatenate(bn_list, axis=0)
    col_to_key = {"note_bn_cm": "txt_bn_cm_emb", "note_bt_en": "txt_bt_en_emb"}
    for col, chunks in extra_lists.items():
        if chunks:
            out[col_to_key.get(col, f"txt_{col}_emb")] = np.concatenate(chunks, axis=0)
    return out


def _encode_prompt_pair(
    model: UnifiedCLIPWrapper,
    prompt_neg: str | list[str],
    prompt_pos: str | list[str],
    device: torch.device,
) -> np.ndarray:
    """Encode negative & positive prompts (single string or ensemble list) into a [2, D] array."""
    neg_list = [prompt_neg] if isinstance(prompt_neg, str) else list(prompt_neg)
    pos_list = [prompt_pos] if isinstance(prompt_pos, str) else list(prompt_pos)
    with torch.inference_mode():
        neg_emb = model.encode_text(neg_list, device=device, normalize=True).float().mean(dim=0)
        neg_emb = neg_emb / (neg_emb.norm() + 1e-12)
        pos_emb = model.encode_text(pos_list, device=device, normalize=True).float().mean(dim=0)
        pos_emb = pos_emb / (pos_emb.norm() + 1e-12)
    return torch.stack([neg_emb, pos_emb], dim=0).cpu().numpy()


def _zero_shot_scores_from_embeddings(
    model: UnifiedCLIPWrapper,
    img_emb: np.ndarray,
    prompt_neg: str | list[str],
    prompt_pos: str | list[str],
    device: torch.device,
    txt_emb: np.ndarray | None = None,
    fuse_note_weight: float = 0.0,
) -> np.ndarray:
    """Score zero-shot glaucoma probability from image (P1) or image+note (P3) embeddings."""
    p_emb = _encode_prompt_pair(model, prompt_neg, prompt_pos, device)
    scale = float(model.get_logit_scale().detach().cpu().item())

    if fuse_note_weight > 0.0:
        if txt_emb is None:
            raise ValueError("txt_emb must be provided when fuse_note_weight > 0 (Protocol P3).")
        query = (1.0 - fuse_note_weight) * img_emb + fuse_note_weight * txt_emb
        norms = np.linalg.norm(query, axis=-1, keepdims=True) + 1e-12
        query = query / norms
    else:
        query = img_emb

    if hasattr(model, "compute_zero_shot_probs"):
        return model.compute_zero_shot_probs(query, p_emb)

    logits = scale * (query @ p_emb.T)
    logits = logits - logits.max(axis=-1, keepdims=True)
    probs = np.exp(logits)
    probs = probs / probs.sum(axis=-1, keepdims=True)
    return probs[:, 1]


def evaluate_zero_shot(
    model: UnifiedCLIPWrapper,
    val_pack: dict[str, Any],
    test_pack: dict[str, Any],
    prompts: dict[str, dict[str, Any]],
    device: torch.device,
    protocol: str = PROTOCOL_P1,
    fuse_note_weight: float = 0.0,
    n_bootstrap: int = 1000,
    seed: int = 42,
    return_scores: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run paired EN vs BN zero-shot evaluation under Protocol P1 (default, no notes) or P3 (note fusion)."""
    validate_protocol(protocol)
    if protocol == PROTOCOL_P1:
        if fuse_note_weight != 0.0:
            raise ValueError(
                f"Protocol {PROTOCOL_P1} forbids test-time note fusion (got fuse_note_weight={fuse_note_weight})."
            )
        val_txt_en = val_txt_bn = test_txt_en = test_txt_bn = None
        notes_used = False
    elif protocol == PROTOCOL_P3:
        if fuse_note_weight <= 0.0:
            raise ValueError(f"Protocol {PROTOCOL_P3} requires fuse_note_weight > 0.")
        val_txt_en = val_pack["txt_en_emb"]
        val_txt_bn = val_pack["txt_bn_emb"]
        test_txt_en = test_pack["txt_en_emb"]
        test_txt_bn = test_pack["txt_bn_emb"]
        notes_used = True
    else:
        raise ValueError(
            f"evaluate_zero_shot supports {PROTOCOL_P1} and {PROTOCOL_P3} (got '{protocol}')."
        )

    val_en = _zero_shot_scores_from_embeddings(
        model, val_pack["img_emb"],
        prompts["en"]["negative"], prompts["en"]["positive"], device,
        txt_emb=val_txt_en, fuse_note_weight=fuse_note_weight,
    )
    val_bn = _zero_shot_scores_from_embeddings(
        model, val_pack["img_emb"],
        prompts["bn"]["negative"], prompts["bn"]["positive"], device,
        txt_emb=val_txt_bn, fuse_note_weight=fuse_note_weight,
    )
    th_en = select_validation_threshold(val_pack["labels"], val_en)
    th_bn = select_validation_threshold(val_pack["labels"], val_bn)

    test_en = _zero_shot_scores_from_embeddings(
        model, test_pack["img_emb"],
        prompts["en"]["negative"], prompts["en"]["positive"], device,
        txt_emb=test_txt_en, fuse_note_weight=fuse_note_weight,
    )
    test_bn = _zero_shot_scores_from_embeddings(
        model, test_pack["img_emb"],
        prompts["bn"]["negative"], prompts["bn"]["positive"], device,
        txt_emb=test_txt_bn, fuse_note_weight=fuse_note_weight,
    )

    report = evaluate_paired_multilingual_predictions(
        y_true=test_pack["labels"],
        scores_en=test_en,
        scores_bn=test_bn,
        attributes=test_pack["attributes"],
        threshold_en=th_en,
        threshold_bn=th_bn,
    )
    report["protocol"] = protocol
    report["notes_used_at_test"] = notes_used
    report["fuse_note_weight"] = float(fuse_note_weight)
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
    if return_scores:
        return report, {"score_en": test_en, "score_bn": test_bn, "val_score_en": val_en, "val_score_bn": val_bn}
    return report


def evaluate_linear_probe(
    train_pack: dict[str, Any],
    val_pack: dict[str, Any],
    test_pack: dict[str, Any],
    mode: str = "image_only",
    c_values: list[float] = (0.01, 0.1, 1.0, 10.0),
    max_iter: int = 1000,
    n_bootstrap: int = 1000,
    seed: int = 42,
    return_scores: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Train a linear probe under Protocol P2 (`image_only`, no notes) or P3 (`image_note`, secondary)."""
    if mode == "image_only":
        protocol = PROTOCOL_P2
        notes_used = False
        x_tr = train_pack["img_emb"]
        x_va_en = val_pack["img_emb"]
        x_va_bn = val_pack["img_emb"]
        x_te_en = test_pack["img_emb"]
        x_te_bn = test_pack["img_emb"]
    elif mode == "image_note":
        protocol = PROTOCOL_P3
        notes_used = True
        x_tr = np.concatenate([train_pack["img_emb"], train_pack["txt_en_emb"]], axis=-1)
        x_va_en = np.concatenate([val_pack["img_emb"], val_pack["txt_en_emb"]], axis=-1)
        x_va_bn = np.concatenate([val_pack["img_emb"], val_pack["txt_bn_emb"]], axis=-1)
        x_te_en = np.concatenate([test_pack["img_emb"], test_pack["txt_en_emb"]], axis=-1)
        x_te_bn = np.concatenate([test_pack["img_emb"], test_pack["txt_bn_emb"]], axis=-1)
    elif mode == "image_note_bn_cm":
        protocol = PROTOCOL_P3
        notes_used = True
        x_tr = np.concatenate([train_pack["img_emb"], train_pack["txt_en_emb"]], axis=-1)
        x_va_en = np.concatenate([val_pack["img_emb"], val_pack["txt_en_emb"]], axis=-1)
        x_va_bn = np.concatenate([val_pack["img_emb"], val_pack["txt_bn_cm_emb"]], axis=-1)
        x_te_en = np.concatenate([test_pack["img_emb"], test_pack["txt_en_emb"]], axis=-1)
        x_te_bn = np.concatenate([test_pack["img_emb"], test_pack["txt_bn_cm_emb"]], axis=-1)
    elif mode == "text_only":
        protocol = PROTOCOL_P3
        notes_used = True
        x_tr = train_pack["txt_en_emb"]
        x_va_en = val_pack["txt_en_emb"]
        x_va_bn = val_pack["txt_bn_emb"]
        x_te_en = test_pack["txt_en_emb"]
        x_te_bn = test_pack["txt_bn_emb"]
    elif mode == "image_note_bt_en":
        protocol = PROTOCOL_P4
        notes_used = True
        x_tr = np.concatenate([train_pack["img_emb"], train_pack["txt_en_emb"]], axis=-1)
        x_va_en = np.concatenate([val_pack["img_emb"], val_pack["txt_en_emb"]], axis=-1)
        x_va_bn = np.concatenate([val_pack["img_emb"], val_pack["txt_bt_en_emb"]], axis=-1)
        x_te_en = np.concatenate([test_pack["img_emb"], test_pack["txt_en_emb"]], axis=-1)
        x_te_bn = np.concatenate([test_pack["img_emb"], test_pack["txt_bt_en_emb"]], axis=-1)
    elif mode == "text_only_bt_en":
        protocol = PROTOCOL_P4
        notes_used = True
        x_tr = train_pack["txt_en_emb"]
        x_va_en = val_pack["txt_en_emb"]
        x_va_bn = val_pack["txt_bt_en_emb"]
        x_te_en = test_pack["txt_en_emb"]
        x_te_bn = test_pack["txt_bt_en_emb"]
    else:
        raise ValueError(
            f"Invalid linear probe mode '{mode}'. Expected image_only | image_note | image_note_bn_cm | text_only | image_note_bt_en | text_only_bt_en."
        )

    y_tr = train_pack["labels"]
    y_va = val_pack["labels"]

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
    report["protocol"] = protocol
    report["notes_used_at_test"] = notes_used
    report["probe_mode"] = mode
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
    if return_scores:
        return report, {"score_en": scores_en, "score_bn": scores_bn}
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


def evaluate_multi_condition_zero_shot(
    model: UnifiedCLIPWrapper,
    val_pack: dict[str, Any],
    test_pack: dict[str, Any],
    prompts_by_condition: dict[str, dict[str, Any]],
    device: torch.device,
    protocol: str = PROTOCOL_P1,
    fuse_note_weight: float = 0.0,
    reference_condition: str = "en",
    n_bootstrap: int = 1000,
    seed: int = 42,
    return_scores: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Evaluate zero-shot predictions across N language conditions (e.g., en, bn, bn_cm, bt_en) (P1-T11)."""
    validate_protocol(protocol)
    if protocol == PROTOCOL_P1 and fuse_note_weight != 0.0:
        raise ValueError(f"Protocol {PROTOCOL_P1} forbids test-time note fusion.")

    val_scores: dict[str, np.ndarray] = {}
    test_scores: dict[str, np.ndarray] = {}
    thresholds: dict[str, float] = {}

    for cond, p_cfg in prompts_by_condition.items():
        if protocol == PROTOCOL_P1:
            v_txt = t_txt = None
        else:
            txt_key = f"txt_{cond}_emb"
            v_txt = val_pack.get(txt_key)
            t_txt = test_pack.get(txt_key)

        v_sc = _zero_shot_scores_from_embeddings(
            model, val_pack["img_emb"], p_cfg["negative"], p_cfg["positive"],
            device, txt_emb=v_txt, fuse_note_weight=fuse_note_weight,
        )
        t_sc = _zero_shot_scores_from_embeddings(
            model, test_pack["img_emb"], p_cfg["negative"], p_cfg["positive"],
            device, txt_emb=t_txt, fuse_note_weight=fuse_note_weight,
        )
        val_scores[cond] = v_sc
        test_scores[cond] = t_sc
        thresholds[cond] = select_validation_threshold(val_pack["labels"], v_sc)

    report = evaluate_multi_condition_predictions(
        y_true=test_pack["labels"],
        scores_by_condition=test_scores,
        thresholds_by_condition=thresholds,
        attributes=test_pack["attributes"],
        reference_condition=reference_condition,
    )
    report["protocol"] = protocol
    report["notes_used_at_test"] = protocol_uses_notes_at_test(protocol)

    # Paired stats of every non-reference condition vs reference_condition
    stats_vs_ref: dict[str, Any] = {}
    for cond, sc in test_scores.items():
        if cond == reference_condition:
            continue
        stats_vs_ref[cond] = _compute_paired_statistics(
            y_true=test_pack["labels"],
            scores_en=test_scores[reference_condition],
            scores_bn=sc,
            attributes=test_pack["attributes"],
            th_en=thresholds[reference_condition],
            th_bn=thresholds[cond],
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
    report["statistics_vs_reference"] = stats_vs_ref

    if return_scores:
        return report, test_scores
    return report


def evaluate_translate_test_zero_shot(
    model: UnifiedCLIPWrapper,
    val_pack: dict[str, Any],
    test_pack: dict[str, Any],
    en_prompts: dict[str, Any],
    device: torch.device,
    fuse_note_weight: float = 0.35,
    n_bootstrap: int = 1000,
    seed: int = 42,
    return_scores: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Protocol P4 translate-test baseline: score BT-EN notes through English prompts vs EN notes (P4-T05)."""
    if fuse_note_weight <= 0.0:
        raise ValueError("Protocol P4 translate-test note fusion requires fuse_note_weight > 0.")

    val_en = _zero_shot_scores_from_embeddings(
        model, val_pack["img_emb"], en_prompts["negative"], en_prompts["positive"],
        device, txt_emb=val_pack["txt_en_emb"], fuse_note_weight=fuse_note_weight,
    )
    val_bt = _zero_shot_scores_from_embeddings(
        model, val_pack["img_emb"], en_prompts["negative"], en_prompts["positive"],
        device, txt_emb=val_pack["txt_bt_en_emb"], fuse_note_weight=fuse_note_weight,
    )
    th_en = select_validation_threshold(val_pack["labels"], val_en)
    th_bt = select_validation_threshold(val_pack["labels"], val_bt)

    test_en = _zero_shot_scores_from_embeddings(
        model, test_pack["img_emb"], en_prompts["negative"], en_prompts["positive"],
        device, txt_emb=test_pack["txt_en_emb"], fuse_note_weight=fuse_note_weight,
    )
    test_bt = _zero_shot_scores_from_embeddings(
        model, test_pack["img_emb"], en_prompts["negative"], en_prompts["positive"],
        device, txt_emb=test_pack["txt_bt_en_emb"], fuse_note_weight=fuse_note_weight,
    )

    report = evaluate_paired_multilingual_predictions(
        y_true=test_pack["labels"],
        scores_en=test_en,
        scores_bn=test_bt,
        attributes=test_pack["attributes"],
        threshold_en=th_en,
        threshold_bn=th_bt,
    )
    report["protocol"] = PROTOCOL_P4
    report["notes_used_at_test"] = True
    report["target_note_column"] = "note_bt_en"
    report["fuse_note_weight"] = float(fuse_note_weight)
    report["statistics"] = _compute_paired_statistics(
        y_true=test_pack["labels"],
        scores_en=test_en,
        scores_bn=test_bt,
        attributes=test_pack["attributes"],
        th_en=th_en,
        th_bn=th_bt,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    if return_scores:
        return report, {"score_en": test_en, "score_bn": test_bt}
    return report
