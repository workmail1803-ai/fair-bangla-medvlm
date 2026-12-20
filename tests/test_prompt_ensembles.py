"""Unit tests for P1-T02: meaning-equivalent EN/BN/BN-CM prompt ensembles and embedding averaging."""

from __future__ import annotations

import numpy as np
import torch

from fair_bangla_vlm.evaluation.prompts import load_prompts
from fair_bangla_vlm.evaluation.runner import _encode_prompt_pair


class _DeterministicTextEncoder:
    def encode_text(self, texts: list[str], device: torch.device, normalize: bool = True) -> torch.Tensor:
        out = []
        for i, t in enumerate(texts):
            v = torch.zeros(4, device=device)
            v[0] = 1.0 if ("without" in t or "non-" in t or "বিহীন" in t or "ছাড়া" in t or "নেই" in t or "না থাকা" in t) else 0.0
            v[1] = 1.0 - v[0]
            v[2] = (len(t) % 7) * 0.1
            v[3] = (i + 1) * 0.05
            if normalize:
                v = v / v.norm()
            out.append(v)
        return torch.stack(out, dim=0)


def test_prompts_yaml_has_parity_across_en_bn_bncm_and_fairclip() -> None:
    prompts = load_prompts(prompts_file="configs/prompts.yaml")
    for cond in ("en", "bn", "bn_cm", "en_fairclip"):
        assert cond in prompts
    n_en = len(prompts["en"]["positive"])
    assert n_en >= 5
    assert len(prompts["en"]["negative"]) == n_en
    assert len(prompts["bn"]["positive"]) == n_en
    assert len(prompts["bn"]["negative"]) == n_en
    assert len(prompts["bn_cm"]["positive"]) == n_en
    assert len(prompts["bn_cm"]["negative"]) == n_en
    assert prompts["en_fairclip"]["negative"] == ["A photo of non-glaucoma"]
    assert prompts["en_fairclip"]["positive"] == ["A photo of glaucoma"]


def test_encode_prompt_pair_averages_and_normalizes_ensemble() -> None:
    enc = _DeterministicTextEncoder()
    prompts = load_prompts(prompts_file="configs/prompts.yaml")
    pair = _encode_prompt_pair(enc, prompts["en"]["negative"], prompts["en"]["positive"], torch.device("cpu"))
    assert pair.shape == (2, 4)
    # Both ensemble embeddings must be L2-normalized unit vectors
    norms = np.linalg.norm(pair, axis=-1)
    assert np.allclose(norms, [1.0, 1.0], atol=1e-5)
    # Negative and positive centroids should be distinct
    assert pair[0, 0] > pair[0, 1]
    assert pair[1, 1] > pair[1, 0]
