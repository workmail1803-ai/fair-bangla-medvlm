"""Unit tests for P1-T06: HF CLIP and OpenCLIP LoRA encoder placement + per-encoder parameter telemetry."""

from __future__ import annotations

import torch.nn as nn

from fair_bangla_vlm.models.lora_adapter import (
    classify_encoder_module,
    configure_trainable_model,
)
from fair_bangla_vlm.utils.telemetry import count_parameters_by_encoder


class _FakeHFCLIP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.vision_model = nn.ModuleDict(
            {"q_proj": nn.Linear(16, 16), "v_proj": nn.Linear(16, 16), "out_proj": nn.Linear(16, 16)}
        )
        self.text_model = nn.ModuleDict(
            {"q_proj": nn.Linear(16, 16), "v_proj": nn.Linear(16, 16), "out_proj": nn.Linear(16, 16)}
        )


class _FakeOpenCLIPMultilingual(nn.Module):
    """Mirrors `open_clip` xlm-roberta-base-ViT-B-32 naming including `visual.transformer.resblocks`."""

    def __init__(self) -> None:
        super().__init__()
        self.visual = nn.Module()
        self.visual.transformer = nn.Module()
        block = nn.Module()
        block.attn = nn.Module()
        block.attn.out_proj = nn.Linear(16, 16)
        block.mlp = nn.Module()
        block.mlp.c_fc = nn.Linear(16, 32)
        block.mlp.c_proj = nn.Linear(32, 16)
        self.visual.transformer.resblocks = nn.ModuleList([block])

        self.text = nn.Module()
        self.text.transformer = nn.Module()
        layer = nn.Module()
        layer.query = nn.Linear(16, 16)
        layer.value = nn.Linear(16, 16)
        self.text.transformer.layer = nn.ModuleList([layer])


class _FakeWrapper(nn.Module):
    def __init__(self, model: nn.Module, backend: str) -> None:
        super().__init__()
        self.model = model
        self.backend = backend


def test_classify_encoder_handles_openclip_visual_transformer() -> None:
    assert classify_encoder_module("visual.transformer.resblocks.0.attn.out_proj") == "vision"
    assert classify_encoder_module("model.base_model.model.visual.transformer.resblocks.0.mlp.c_fc.lora_A.default.weight") == "vision"
    assert classify_encoder_module("text.transformer.encoder.layer.0.attention.self.query") == "text"
    assert classify_encoder_module("transformer.resblocks.0.attn.out_proj") == "text"
    assert classify_encoder_module("vision_model.encoder.layers.0.self_attn.q_proj") == "vision"
    assert classify_encoder_module("text_model.encoder.layers.0.self_attn.v_proj") == "text"


def test_openclip_vision_only_text_only_and_both_placements() -> None:
    # vision_only must adapt visual.transformer.* and ZERO text params
    w_vis = _FakeWrapper(_FakeOpenCLIPMultilingual(), backend="open_clip")
    w_vis, targets_vis = configure_trainable_model(w_vis, method="proposed", rank=4, placement="vision_only")
    counts_vis = count_parameters_by_encoder(w_vis)
    assert len(targets_vis) == 3  # out_proj, c_fc, c_proj
    assert counts_vis["vision"] > 0
    assert counts_vis["text"] == 0

    # text_only must adapt text.transformer.* and ZERO vision params
    w_txt = _FakeWrapper(_FakeOpenCLIPMultilingual(), backend="open_clip")
    w_txt, targets_txt = configure_trainable_model(w_txt, method="proposed", rank=4, placement="text_only")
    counts_txt = count_parameters_by_encoder(w_txt)
    assert len(targets_txt) == 2  # query, value
    assert counts_txt["text"] > 0
    assert counts_txt["vision"] == 0

    # both must adapt both vision and text
    w_both = _FakeWrapper(_FakeOpenCLIPMultilingual(), backend="open_clip")
    w_both, _ = configure_trainable_model(w_both, method="proposed", rank=4, placement="both")
    counts_both = count_parameters_by_encoder(w_both)
    assert counts_both["vision"] > 0 and counts_both["text"] > 0


def test_hf_clip_placements_and_per_encoder_telemetry() -> None:
    w_vis = _FakeWrapper(_FakeHFCLIP(), backend="hf_clip")
    configure_trainable_model(w_vis, method="proposed", rank=4, placement="vision_only")
    c_vis = count_parameters_by_encoder(w_vis)
    assert c_vis["vision"] > 0 and c_vis["text"] == 0

    w_txt = _FakeWrapper(_FakeHFCLIP(), backend="hf_clip")
    configure_trainable_model(w_txt, method="proposed", rank=4, placement="text_only")
    c_txt = count_parameters_by_encoder(w_txt)
    assert c_txt["text"] > 0 and c_txt["vision"] == 0
