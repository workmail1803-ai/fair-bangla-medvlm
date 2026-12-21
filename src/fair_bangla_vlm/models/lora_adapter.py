"""PEFT LoRA adapter injection with exact vision/text encoder classification for HF CLIP and OpenCLIP (P1-T06)."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from peft import LoraConfig, PeftModel, get_peft_model

from fair_bangla_vlm.models.vlm_wrapper import UnifiedCLIPWrapper


def classify_encoder_module(module_name: str) -> str:
    """Classify a named module/parameter into 'vision', 'text', or 'other'.

    Crucially checks vision prefixes BEFORE generic 'transformer.' tokens because OpenCLIP's
    vision encoder uses `visual.transformer.resblocks.*` (which contains `transformer.`).
    """
    # Strip PEFT / wrapper prefixes cleanly
    low = module_name.lower()
    for prefix in ("model.", "base_model.model.", "base_model."):
        while low.startswith(prefix):
            low = low[len(prefix) :]

    # Vision checks FIRST (takes priority over `.transformer.` inside `visual.transformer.`)
    if (
        low.startswith(("vision_model", "visual", "visual_projection"))
        or ".vision_model." in low
        or ".visual." in low
    ):
        return "vision"

    # Text checks SECOND
    if (
        low.startswith(("text_model", "text", "transformer", "text_projection", "token_embedding", "ln_final"))
        or ".text_model." in low
        or ".text." in low
        or ".transformer." in low
    ):
        return "text"

    return "other"


def _discover_encoder_targets(
    model: nn.Module,
    encoder: str,
    include_mlp_for_fused_attn: bool = True,
) -> list[str]:
    """Discover Linear LoRA target modules inside a single encoder ('vision' or 'text').

    For standard HF CLIP / XLM-R where Q/K/V/O are separate `nn.Linear` modules, targets attention
    projections (`q_proj`, `k_proj`, `v_proj`, `out_proj`, `query`, `key`, `value`, `qkv`).
    For OpenCLIP blocks where QKV is fused inside `nn.MultiheadAttention` (so only `out_proj` is
    an `nn.Linear`), optionally also adapts MLP projections (`c_fc`, `c_proj`, `fc1`, `fc2`) so
    vision adapter capacity is comparable across backbones (ADR-013).
    """
    qkv_suffixes = ("q_proj", "k_proj", "v_proj", "out_proj", "query", "key", "value", "qkv")
    fused_extra_suffixes = ("out_proj", "c_fc", "c_proj", "fc1", "fc2", "dense")

    attn_hits: list[str] = []
    has_explicit_qkv = False
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if classify_encoder_module(name) != encoder:
            continue
        leaf = name.split(".")[-1]
        if leaf in qkv_suffixes:
            attn_hits.append(name)
            if leaf in ("q_proj", "k_proj", "v_proj", "query", "key", "value", "qkv"):
                has_explicit_qkv = True

    if has_explicit_qkv or (attn_hits and not include_mlp_for_fused_attn):
        return attn_hits

    # Fused MultiheadAttention fallback (e.g., OpenCLIP VisualTransformer)
    fallback_hits: list[str] = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if classify_encoder_module(name) != encoder:
            continue
        leaf = name.split(".")[-1]
        if leaf in fused_extra_suffixes:
            fallback_hits.append(name)
    return fallback_hits or attn_hits


def _discover_target_modules(
    wrapper: UnifiedCLIPWrapper,
    placement: str,
    include_mlp_for_fused_attn: bool = True,
) -> list[str]:
    """Select exact Linear LoRA target module paths based on encoder placement."""
    placement = placement.lower()
    if placement not in ("both", "vision_only", "text_only"):
        raise ValueError(f"Invalid LoRA placement '{placement}'. Choose both | vision_only | text_only.")

    encoders = ("vision", "text") if placement == "both" else ("vision",) if placement == "vision_only" else ("text",)
    targets: list[str] = []
    for enc in encoders:
        enc_targets = _discover_encoder_targets(
            wrapper.model,
            encoder=enc,
            include_mlp_for_fused_attn=include_mlp_for_fused_attn,
        )
        if not enc_targets:
            raise RuntimeError(
                f"No nn.Linear LoRA target modules discovered for encoder='{enc}' "
                f"(backend={getattr(wrapper, 'backend', 'unknown')}, placement={placement})."
            )
        targets.extend(enc_targets)
    return targets


def configure_trainable_model(
    wrapper: UnifiedCLIPWrapper,
    method: str,
    rank: int = 8,
    alpha: int = 16,
    dropout: float = 0.05,
    placement: str = "both",
    include_mlp_for_fused_attn: bool = True,
) -> tuple[UnifiedCLIPWrapper, list[str]]:
    """Configure model for either full fine-tuning (ERM/FairCLIP) or PEFT LoRA fine-tuning."""
    if method in ("full_ft", "fairclip_repro"):
        for p in wrapper.model.parameters():
            p.requires_grad = True
        return wrapper, ["ALL_PARAMETERS"]

    # Freeze entire base model before injecting LoRA
    for p in wrapper.model.parameters():
        p.requires_grad = False

    # Prevent reentrant grad-checkpointing from dropping LoRA gradients on OpenCLIP blocks
    if getattr(wrapper, "backend", "") == "open_clip" and hasattr(wrapper.model, "set_grad_checkpointing"):
        wrapper.model.set_grad_checkpointing(False)
    elif hasattr(wrapper.model, "enable_input_require_grads"):
        wrapper.model.enable_input_require_grads()

    targets = _discover_target_modules(
        wrapper,
        placement=placement,
        include_mlp_for_fused_attn=include_mlp_for_fused_attn,
    )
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
    if method not in ("full_ft", "fairclip_repro") and isinstance(wrapper.model, PeftModel):
        wrapper.model.save_pretrained(str(out))
    else:
        torch.save(wrapper.model.state_dict(), out / "full_model_state.pt")
    return out
