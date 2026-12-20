"""GPU memory, trainable parameter ratio, and GPU-hour telemetry (Table 5.1 & Sec. 3.3)."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn


@dataclass
class RunTelemetry:
    device_name: str
    total_vram_gb: float
    peak_vram_allocated_mb: float
    peak_vram_reserved_mb: float
    total_params: int
    trainable_params: int
    trainable_param_pct: float
    trainable_params_by_encoder: dict[str, int]
    elapsed_seconds: float
    gpu_hours: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def resolve_amp_dtype(precision: str, device: torch.device) -> torch.dtype | None:
    if device.type != "cuda":
        return None
    p = precision.lower()
    if p == "fp32":
        return None
    if p == "bf16":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if p == "fp16":
        return torch.float16
    if p == "auto":
        # Prefer bf16 on Ampere+ (A100/L4/H100), fp16 on Turing (T4)
        major, _ = torch.cuda.get_device_capability(device)
        return torch.bfloat16 if major >= 8 and torch.cuda.is_bf16_supported() else torch.float16
    raise ValueError(f"Unsupported precision: {precision}")


def count_parameters(model: nn.Module) -> tuple[int, int, float]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pct = (100.0 * trainable / total) if total > 0 else 0.0
    return total, trainable, pct


def count_parameters_by_encoder(model: nn.Module) -> dict[str, int]:
    """Return trainable parameter counts broken down into vision, text, and other encoders (P1-T06)."""
    from fair_bangla_vlm.models.lora_adapter import classify_encoder_module

    counts = {"vision": 0, "text": 0, "other": 0}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        enc = classify_encoder_module(name)
        counts[enc] = counts.get(enc, 0) + int(p.numel())
    return counts


class GPUTelemetryTracker:
    """Tracks peak VRAM and wall-clock GPU-hours for environmental & efficiency reporting."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._start_time: float | None = None

    def start(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        self._start_time = time.perf_counter()

    def finish(self, model: nn.Module) -> RunTelemetry:
        elapsed = time.perf_counter() - (self._start_time or time.perf_counter())
        total_params, trainable_params, pct = count_parameters(model)
        by_encoder = count_parameters_by_encoder(model)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            props = torch.cuda.get_device_properties(self.device)
            device_name = props.name
            total_vram_gb = props.total_memory / (1024**3)
            peak_alloc_mb = torch.cuda.max_memory_allocated(self.device) / (1024**2)
            peak_res_mb = torch.cuda.max_memory_reserved(self.device) / (1024**2)
            gpu_hours = elapsed / 3600.0
        else:
            device_name = "CPU"
            total_vram_gb = 0.0
            peak_alloc_mb = 0.0
            peak_res_mb = 0.0
            gpu_hours = 0.0

        return RunTelemetry(
            device_name=device_name,
            total_vram_gb=round(total_vram_gb, 2),
            peak_vram_allocated_mb=round(peak_alloc_mb, 2),
            peak_vram_reserved_mb=round(peak_res_mb, 2),
            total_params=total_params,
            trainable_params=trainable_params,
            trainable_param_pct=round(pct, 4),
            trainable_params_by_encoder=by_encoder,
            elapsed_seconds=round(elapsed, 2),
            gpu_hours=round(gpu_hours, 6),
        )
