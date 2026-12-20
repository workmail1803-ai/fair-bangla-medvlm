"""Stage 3 Trainer: LoRA + Sinkhorn OT + Cross-Lingual Consistency with strict validation ES-AUC selection."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from fair_bangla_vlm.evaluation.runner import (
    evaluate_zero_shot,
    extract_paired_embeddings,
)
from fair_bangla_vlm.losses.objectives import Stage3Objective
from fair_bangla_vlm.models.lora_adapter import save_adapter_or_weights
from fair_bangla_vlm.models.vlm_wrapper import UnifiedCLIPWrapper
from fair_bangla_vlm.utils.telemetry import GPUTelemetryTracker, resolve_amp_dtype


def _build_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_ratio: float = 0.1,
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_stage3(
    model: UnifiedCLIPWrapper,
    objective: Stage3Objective,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    prompts: dict[str, dict[str, str]],
    cfg_train: dict[str, Any],
    ot_attributes: list[str],
    method: str,
    device: torch.device,
    precision: str = "fp16",
    run_dir: str | Path = "outputs/stage3/run",
    seed: int = 42,
    n_bootstrap: int = 1000,
) -> dict[str, Any]:
    """Train Stage 3 model on Colab GPU with AMP, grad accumulation, and validation ES-AUC checkpointing."""
    out_dir = Path(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "best_checkpoint"

    amp_dtype = resolve_amp_dtype(precision, device)
    use_scaler = amp_dtype == torch.float16 and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    params = [p for p in model.parameters() if p.requires_grad]
    params += [p for p in objective.parameters() if p.requires_grad]

    epochs = int(cfg_train["epochs"])
    grad_accum = max(1, int(cfg_train.get("grad_accum_steps", 1)))
    max_grad_norm = float(cfg_train.get("max_grad_norm", 1.0))

    optimizer = torch.optim.AdamW(
        params,
        lr=float(cfg_train["lr"]),
        weight_decay=float(cfg_train.get("weight_decay", 1e-2)),
    )
    steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum))
    scheduler = _build_cosine_scheduler(
        optimizer,
        total_steps=epochs * steps_per_epoch,
        warmup_ratio=float(cfg_train.get("warmup_ratio", 0.1)),
    )

    tracker = GPUTelemetryTracker(device)
    tracker.start()

    history: list[dict[str, Any]] = []
    best_val_score = -float("inf")
    best_epoch = 0
    best_trainable_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, epochs + 1):
        model.train()
        objective.train()
        optimizer.zero_grad(set_to_none=True)

        running: dict[str, float] = {}
        n_batches = 0

        pbar = tqdm(train_loader, desc=f"[{method}] Epoch {epoch}/{epochs}", leave=False)
        for step_idx, batch in enumerate(pbar, start=1):
            pixels = batch["pixel_values"].to(device, non_blocking=True)
            batch_attrs = {k: list(batch[k]) for k in ot_attributes if k in batch}

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                img_e, en_e, bn_e, scale = model.forward_paired(pixels, batch["note_en"], batch["note_bn"])
                loss, diag = objective(img_e, en_e, bn_e, scale, batch_attrs)
                scaled_loss = loss / grad_accum

            if use_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                if use_scaler:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            for k, v in diag.items():
                running[k] = running.get(k, 0.0) + v
            n_batches += 1
            pbar.set_postfix(loss=f"{diag['loss_total']:.3f}", ot=f"{diag['loss_ot']:.4f}", cl=f"{diag['loss_cl']:.3f}")

        train_metrics = {k: round(v / max(1, n_batches), 5) for k, v in running.items()}

        # Validation evaluation (strictly on validation split!)
        val_pack = extract_paired_embeddings(model, val_loader, device, amp_dtype)
        val_report = evaluate_zero_shot(
            model,
            val_pack=val_pack,
            test_pack=val_pack,
            prompts=prompts,
            device=device,
            n_bootstrap=0,
            seed=seed,
        )
        val_summary = val_report["summary"]
        val_sel_metric = val_summary["mean_es_auc"]
        if not math.isfinite(val_sel_metric):
            val_sel_metric = val_summary["auc_en"] if math.isfinite(val_summary["auc_en"]) else 0.0

        epoch_record = {
            "epoch": epoch,
            "train": train_metrics,
            "val_summary": val_summary,
        }
        history.append(epoch_record)
        print(
            f"[Epoch {epoch:02d}/{epochs}] "
            f"loss={train_metrics.get('loss_total', 0):.4f} "
            f"ot={train_metrics.get('loss_ot', 0):.5f} "
            f"cl={train_metrics.get('loss_cl', 0):.4f} | "
            f"val_auc_en={val_summary['auc_en']} val_auc_bn={val_summary['auc_bn']} "
            f"val_mean_es_auc={val_summary['mean_es_auc']} "
            f"val_agree={val_summary['cross_lingual_agreement']}"
        )

        if val_sel_metric > best_val_score:
            best_val_score = val_sel_metric
            best_epoch = epoch
            save_adapter_or_weights(model, ckpt_dir, method=method)
            best_trainable_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
                if any(k.endswith(n) or k == n for n, p in model.named_parameters() if p.requires_grad)
            }

    # Reload best validation checkpoint strictly before final test evaluation (Sec. 4.4)
    if best_trainable_state:
        model.load_state_dict(best_trainable_state, strict=False)

    # Final held-out test set evaluation (evaluated ONCE at the end)
    val_pack = extract_paired_embeddings(model, val_loader, device, amp_dtype)
    test_pack = extract_paired_embeddings(model, test_loader, device, amp_dtype)
    test_report = evaluate_zero_shot(
        model,
        val_pack=val_pack,
        test_pack=test_pack,
        prompts=prompts,
        device=device,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    telemetry = tracker.finish(model)

    summary_payload = {
        "method": method,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_mean_es_auc": round(best_val_score, 4),
        "checkpoint_dir": str(ckpt_dir),
        "telemetry": telemetry.to_dict(),
        "history": history,
        "test_report": test_report,
    }
    (out_dir / "results.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    return summary_payload
