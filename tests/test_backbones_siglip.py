"""Unit tests for P1-T13: SigLIP sigmoid scoring with logit_bias vs CLIP softmax and Stage 2 config."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from fair_bangla_vlm.models.vlm_wrapper import UnifiedCLIPWrapper
from fair_bangla_vlm.utils.config import load_config


def test_siglip_sigmoid_scoring_uses_logit_bias() -> None:
    # Build bare wrapper without downloading weights
    wrapper = object.__new__(UnifiedCLIPWrapper)
    nn.Module.__init__(wrapper)
    wrapper.model = nn.Module()
    wrapper.model.logit_scale = nn.Parameter(torch.tensor(np.log(10.0), dtype=torch.float32))
    wrapper.model.logit_bias = nn.Parameter(torch.tensor(-10.0, dtype=torch.float32))
    wrapper.uses_sigmoid = True

    q = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    p_emb = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)  # [neg, pos]
    probs_sig = wrapper.compute_zero_shot_probs(q, p_emb)

    # First sample matches neg prompt -> low prob; second matches pos prompt -> high prob
    assert probs_sig[0] < 0.05
    assert probs_sig[1] > 0.95

    # Verify logit_bias actually affects sigmoid output (unlike softmax where additive bias cancels out)
    wrapper.model.logit_bias.data.fill_(5.0)
    probs_sig_shifted = wrapper.compute_zero_shot_probs(q, p_emb)
    assert not np.allclose(probs_sig, probs_sig_shifted)

    # Softmax mode must be invariant to logit_bias
    wrapper.uses_sigmoid = False
    probs_sm_1 = wrapper.compute_zero_shot_probs(q, p_emb)
    wrapper.model.logit_bias.data.fill_(-50.0)
    probs_sm_2 = wrapper.compute_zero_shot_probs(q, p_emb)
    assert np.allclose(probs_sm_1, probs_sm_2)


def test_stage2_config_lists_all_four_adr009_backbones() -> None:
    cfg = load_config("configs/stage2_eval.yaml")
    names = [b["name"] for b in cfg["stage2"]["backbones"]]
    assert names == ["clip_vit_b16", "biomedclip_vit_b16", "mclip_xlmr_vit_b32", "siglip_i18n_vit_b16"]
    siglip_cfg = next(b for b in cfg["stage2"]["backbones"] if b["name"] == "siglip_i18n_vit_b16")
    assert siglip_cfg["scoring"] == "sigmoid"
