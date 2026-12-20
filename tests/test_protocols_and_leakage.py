"""Unit tests for P1-T01: test-time note leakage removal and protocols P1, P2, P3."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from fair_bangla_vlm.evaluation.runner import (
    PROTOCOL_P1,
    PROTOCOL_P2,
    PROTOCOL_P3,
    evaluate_linear_probe,
    evaluate_zero_shot,
)


class _DummyCLIP:
    """Fast deterministic mock CLIP wrapper for unit testing protocols without weights."""

    def __init__(self, dim: int = 8) -> None:
        self.dim = dim
        self._scale = torch.tensor(10.0)

    def encode_text(self, texts: list[str], device: torch.device, normalize: bool = True) -> torch.Tensor:
        vecs = []
        for t in texts:
            seed = sum(ord(c) for c in t) % 997
            rng = np.random.default_rng(seed)
            v = rng.normal(size=(self.dim,)).astype(np.float32)
            if normalize:
                v = v / (np.linalg.norm(v) + 1e-12)
            vecs.append(v)
        return torch.tensor(np.stack(vecs, axis=0), device=device)

    def get_logit_scale(self) -> torch.Tensor:
        return self._scale


def _make_pack(n: int = 40, dim: int = 8, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    labels = np.array([0] * (n // 2) + [1] * (n - n // 2), dtype=int)
    img = rng.normal(size=(n, dim)).astype(np.float32)
    img[:, 0] += labels * 1.5
    img /= np.linalg.norm(img, axis=-1, keepdims=True) + 1e-12
    txt_en = rng.normal(size=(n, dim)).astype(np.float32)
    txt_en /= np.linalg.norm(txt_en, axis=-1, keepdims=True) + 1e-12
    txt_bn = rng.normal(size=(n, dim)).astype(np.float32)
    txt_bn /= np.linalg.norm(txt_bn, axis=-1, keepdims=True) + 1e-12
    return {
        "patient_id": np.array([f"p{i}" for i in range(n)]),
        "img_emb": img,
        "txt_en_emb": txt_en,
        "txt_bn_emb": txt_bn,
        "labels": labels,
        "attributes": {
            "race": np.array(["Asian", "Black", "White"] * (n // 3 + 1))[:n],
            "gender": np.array(["Female", "Male"] * (n // 2 + 1))[:n],
        },
    }


def test_p1_invariant_to_note_embedding_changes() -> None:
    model = _DummyCLIP(dim=8)
    prompts = {
        "en": {"negative": "non-glaucoma", "positive": "glaucoma"},
        "bn": {"negative": "গ্লুকোমা নেই", "positive": "গ্লুকোমা আছে"},
    }
    val_a = _make_pack(40, seed=1)
    test_a = _make_pack(40, seed=2)

    # Completely scramble note embeddings (and even remove them)
    val_b = {**val_a, "txt_en_emb": val_a["txt_en_emb"] * -5.0 + 99.0, "txt_bn_emb": np.zeros_like(val_a["txt_bn_emb"])}
    test_b = {k: v for k, v in test_a.items() if k not in ("txt_en_emb", "txt_bn_emb")}

    rep_a, scores_a = evaluate_zero_shot(
        model, val_a, test_a, prompts, torch.device("cpu"),
        protocol=PROTOCOL_P1, n_bootstrap=20, return_scores=True,
    )
    rep_b, scores_b = evaluate_zero_shot(
        model, val_b, test_b, prompts, torch.device("cpu"),
        protocol=PROTOCOL_P1, n_bootstrap=20, return_scores=True,
    )

    assert rep_a["protocol"] == PROTOCOL_P1
    assert rep_a["notes_used_at_test"] is False
    assert np.allclose(scores_a["score_en"], scores_b["score_en"])
    assert np.allclose(scores_a["score_bn"], scores_b["score_bn"])


def test_p1_forbids_nonzero_note_fusion() -> None:
    model = _DummyCLIP(dim=8)
    prompts = {"en": {"negative": "a", "positive": "b"}, "bn": {"negative": "c", "positive": "d"}}
    pack = _make_pack(20, seed=3)
    with pytest.raises(ValueError, match="forbids test-time note fusion"):
        evaluate_zero_shot(model, pack, pack, prompts, torch.device("cpu"), protocol=PROTOCOL_P1, fuse_note_weight=0.35)


def test_p2_image_probe_uses_no_text_features_and_p3_labels_notes_used() -> None:
    tr = _make_pack(60, seed=10)
    va = _make_pack(40, seed=11)
    te = _make_pack(40, seed=12)

    # Strip text embeddings completely for P2
    tr_notxt = {k: v for k, v in tr.items() if not k.startswith("txt_")}
    va_notxt = {k: v for k, v in va.items() if not k.startswith("txt_")}
    te_notxt = {k: v for k, v in te.items() if not k.startswith("txt_")}

    p2_a, sc_a = evaluate_linear_probe(tr, va, te, mode="image_only", n_bootstrap=20, return_scores=True)
    p2_b, sc_b = evaluate_linear_probe(tr_notxt, va_notxt, te_notxt, mode="image_only", n_bootstrap=20, return_scores=True)

    assert p2_a["protocol"] == PROTOCOL_P2
    assert p2_a["notes_used_at_test"] is False
    assert np.allclose(sc_a["score_en"], sc_b["score_en"])
    assert np.allclose(sc_a["score_en"], sc_a["score_bn"])
    assert p2_a["summary"]["auc_gap_en_minus_bn"] == 0.0

    p3 = evaluate_linear_probe(tr, va, te, mode="image_note", n_bootstrap=20)
    assert p3["protocol"] == PROTOCOL_P3
    assert p3["notes_used_at_test"] is True
