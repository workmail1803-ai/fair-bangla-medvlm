"""Unit tests for Stage 2 Protocol P3 text-only leakage ceiling & Protocol P4 translate-test (P4-T04, P4-T05)."""

from __future__ import annotations

import numpy as np
import torch

from fair_bangla_vlm.evaluation.runner import (
    PROTOCOL_P3,
    PROTOCOL_P4,
    evaluate_linear_probe,
    evaluate_translate_test_zero_shot,
)


def _fake_pack(n: int, d: int = 8, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    y = (np.arange(n) % 2).astype(int)
    signal = (2 * y - 1).astype(np.float32)[:, None]
    img = rng.normal(0, 1, size=(n, d)).astype(np.float32)
    txt_en = rng.normal(0, 0.4, size=(n, d)).astype(np.float32) + 1.2 * signal
    txt_bn = rng.normal(0, 0.6, size=(n, d)).astype(np.float32) + 0.8 * signal
    txt_cm = rng.normal(0, 0.5, size=(n, d)).astype(np.float32) + 1.0 * signal
    txt_bt = rng.normal(0, 0.45, size=(n, d)).astype(np.float32) + 1.1 * signal
    # Normalize rows like CLIP embeddings
    for arr in (img, txt_en, txt_bn, txt_cm, txt_bt):
        arr /= np.linalg.norm(arr, axis=-1, keepdims=True) + 1e-8
    attrs = {
        "race": np.array(["asian", "black", "white"][:3] * (n // 3) + ["white"] * (n % 3)),
        "gender": np.array(["female", "male"] * (n // 2) + ["female"] * (n % 2)),
        "ethnicity": np.array(["non-hispanic"] * n),
        "language": np.array(["english"] * n),
    }
    return {
        "patient_id": np.array([f"p_{i}" for i in range(n)]),
        "img_emb": img,
        "txt_en_emb": txt_en,
        "txt_bn_emb": txt_bn,
        "txt_bn_cm_emb": txt_cm,
        "txt_bt_en_emb": txt_bt,
        "labels": y,
        "attributes": attrs,
    }


def test_p3_text_only_leakage_ceiling_ignores_image_embeddings() -> None:
    tr = _fake_pack(60, seed=1)
    va = _fake_pack(30, seed=2)
    te = _fake_pack(30, seed=3)

    rep1, sc1 = evaluate_linear_probe(
        tr, va, te, mode="text_only", c_values=[1.0], n_bootstrap=20, seed=42, return_scores=True
    )
    te_scrambled = dict(te)
    te_scrambled["img_emb"] = np.zeros_like(te["img_emb"])
    rep2, sc2 = evaluate_linear_probe(
        tr, va, te_scrambled, mode="text_only", c_values=[1.0], n_bootstrap=20, seed=42, return_scores=True
    )

    assert rep1["protocol"] == PROTOCOL_P3
    assert rep1["notes_used_at_test"] is True
    assert np.allclose(sc1["score_en"], sc2["score_en"])
    assert np.allclose(sc1["score_bn"], sc2["score_bn"])
    assert rep1["summary"]["auc_en"] > 0.85


def test_p4_translate_test_probe_and_zero_shot() -> None:
    tr = _fake_pack(60, seed=4)
    va = _fake_pack(30, seed=5)
    te = _fake_pack(30, seed=6)

    rep_p4, _ = evaluate_linear_probe(
        tr, va, te, mode="image_note_bt_en", c_values=[1.0], n_bootstrap=20, seed=42, return_scores=True
    )
    assert rep_p4["protocol"] == PROTOCOL_P4
    assert rep_p4["notes_used_at_test"] is True

    class _DummyModel:
        def get_logit_scale(self):
            return torch.tensor(10.0)

        def encode_text(self, texts, device, normalize=True):
            d = te["img_emb"].shape[1]
            v = torch.ones((len(texts), d), dtype=torch.float32)
            if len(texts) >= 1 and "without" in texts[0]:
                v = -v
            return v / (v.norm(dim=-1, keepdim=True) + 1e-8)

        def compute_zero_shot_probs(self, q, p):
            logits = q @ p.T
            e = np.exp(logits - logits.max(axis=-1, keepdims=True))
            return e[:, 1] / e.sum(axis=-1)

    rep_zs, _ = evaluate_translate_test_zero_shot(
        _DummyModel(),
        va,
        te,
        en_prompts={"negative": ["without glaucoma"], "positive": ["with glaucoma"]},
        device=torch.device("cpu"),
        fuse_note_weight=0.35,
        n_bootstrap=20,
        seed=42,
        return_scores=True,
    )
    assert rep_zs["protocol"] == PROTOCOL_P4
    assert rep_zs["notes_used_at_test"] is True
    assert rep_zs["target_note_column"] == "note_bt_en"
