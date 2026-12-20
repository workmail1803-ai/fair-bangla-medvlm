"""PEFT LoRA adapter injection with configurable rank and encoder placement (Sec. 4.2 & Sec. 5.3)."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from peft import LoraConfig, PeftModel, get_peft_model

from fair_bangla_vlm.models.vlm_wrapper import UnifiedCLIPWrapper


def _discover_target_modules(wrapper: UnifiedCLIPWrapper, placement: str) -> list[str]:
    """Select exact Linear attention projection module paths based on encoder placement."""
    placement = placement.lower()
    if placement not in ("both", "vision_only", "text_only"):
        raise ValueError(f"Invalid LoRA placement '{placement}'. Choose both | vision_only | text_only.")

    target_full_names: list[str] = []
    attn_suffixes = ("q_proj", "k_proj", "v_proj", "out_proj", "query", "key", "value")
    fallback_suffixes = ("out_proj", "c_fc", "c_proj", "dense")

    def _matches_encoder(name: str) -> bool:
        low = name.lower()
        is_vision = any(tok in low for tok in ("vision_model", "visual.", "visual_projection"))
        is_text = any(tok in low for tok in ("text_model", "text.", "transformer.", "text_projection"))
        if placement == "vision_only":
            return is_vision and not is_text
        if placement == "text_only":
            return is_text and not is_vision
        return is_vision or is_text

    for name, module in wrapper.model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if not _matches_encoder(name):
            continue
        leaf = name.split(".")[-1]
        if leaf in attn_suffixes:
            target_full_names.append(name)

    # Fallback for OpenCLIP blocks where QKV is fused inside MultiheadAttention
    if not target_full_names:
        for name, module in wrapper.model.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            if not _matches_encoder(name):
                continue
            leaf = name.split(".")[-1]
            if leaf in fallback_suffixes:
                target_full_names.append(name)

    if not target_full_names:
        raise RuntimeError(
            f"No nn.Linear LoRA target modules discovered for backend={wrapper.backend}, placement={placement}."
        )
    return target_full_names


def configure_trainable_model(
    wrapper: UnifiedCLIPWrapper,
    method: str,
    rank: int = 8,
    alpha: int = 16,
    dropout: float = 0.05,
    placement: str = "both",
) -> tuple[UnifiedCLIPWrapper, list[str]]:
    """Configure model for either full fine-tuning (ERM baseline) or PEFT LoRA fine-tuning."""
    if method == "full_ft":
        for p in wrapper.model.parameters():
            p.requires_grad = True
        return wrapper, ["ALL_PARAMETERS"]

    # Freeze entire base model before injecting LoRA
    for p in wrapper.model.parameters():
        p.requires_grad = False

    targets = _discover_target_modules(wrapper, placement=placement)
    lora_cfg = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        target_modules=targets,
    )
    wrapper.model = get_peft_model(wrapper.model, lora_cfg)
    return wrapper, targets


def save_adapter_or_weights(wrapper: UnifiedCLIPWrapper, save_dir: str | Path, method: str) -> Path:
    """Save lightweight LoRA adapter weights (~2-8 MB) or full model state dict."""
    out = Path(save_dir)
    out.mkdir(parents=True, exist_ok=True)
    if method != "full_ft" and isinstance(wrapper.model, PeftModel):
        wrapper.model.save_pretrained(str(out))
    else:
        torch.save(wrapper.model.state_dict(), out / "full_model_state.pt")
    return out
