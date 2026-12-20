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
    PROTOCOL_P1,
    evaluate_zero_shot,
    extract_paired_embeddings,
    protocol_uses_notes_at_test,
    validate_protocol,
)
from fair_bangla_vlm.evaluation.stats import save_test_scores_csv
from fair_bangla_vlm.losses.objectives import Stage3Objective
from fair_bangla_vlm.models.lora_adapter import save_adapter_or_weights
from fair_bangla_vlm.models.vlm_wrapper import UnifiedCLIPWrapper
from fair_bangla_vlm.training.selection import (
    ADR003CheckpointSelector,
    DEFAULT_SELECTION_ATTRIBUTES,
    DEFAULT_SELECTION_LANGUAGES,
)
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
    protocol: str = PROTOCOL_P1,
    auc_floor_ref_val: float | None = None,
    skip_test: bool = False,
) -> dict[str, Any]:
    """Train Stage 3 model on Colab GPU with AMP, grad accumulation, and validation ES-AUC checkpointing."""
    validate_protocol(protocol)
    if protocol != PROTOCOL_P1:
        raise ValueError(f"Stage 3 trainer must evaluate under primary protocol '{PROTOCOL_P1}', got '{protocol}'.")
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

    opt_name = str(cfg_train.get("optimizer", "adamw")).lower()
    if opt_name == "adam":
        betas = tuple(float(b) for b in cfg_train.get("adam_betas", [0.9, 0.999]))
        eps = float(cfg_train.get("adam_eps", 1e-8))
        optimizer: torch.optim.Optimizer = torch.optim.Adam(
            params,
            lr=float(cfg_train["lr"]),
            betas=betas,
            eps=eps,
            weight_decay=float(cfg_train.get("weight_decay", 6e-5)),
        )
    else:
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

    sel_cfg = cfg_train.get("selection", {})
    selector = ADR003CheckpointSelector(
        attributes=sel_cfg.get("attributes", DEFAULT_SELECTION_ATTRIBUTES),
        languages=sel_cfg.get("languages", DEFAULT_SELECTION_LANGUAGES),
        auc_floor_reference=str(sel_cfg.get("auc_floor_reference", "plain_lora")),
        auc_floor_ref_val=auc_floor_ref_val,
        auc_floor_margin_pct=float(sel_cfg.get("auc_floor_margin", 1.0)),
    )

    history: list[dict[str, Any]] = []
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
                if method == "fairclip_repro":
                    img_e = model.encode_image(pixels, normalize=True)
                    en_e = model.encode_text(batch["note_en"], device=device, normalize=True)
                    bn_e = None
                    scale = model.get_logit_scale()
                else:
                    img_e, en_e, bn_e, scale = model.forward_paired(pixels, batch["note_en"], batch["note_bn"])
                loss, diag = objective(img_e, en_e, bn_e, scale, batch_attrs)
                scaled_loss = loss / grad_accum

            if use_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                stepped = True
                if use_scaler:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
                    scale_before = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    stepped = scaler.get_scale() >= scale_before
                else:
                    torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
                    optimizer.step()
                if stepped:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            for k, v in diag.items():
                running[k] = running.get(k, 0.0) + v
            n_batches += 1
            pbar.set_postfix(loss=f"{diag['loss_total']:.3f}", ot=f"{diag['loss_ot']:.4f}", cl=f"{diag['loss_cl']:.3f}")

        train_metrics = {k: round(v / max(1, n_batches), 5) for k, v in running.items()}

        # Validation evaluation (strictly on validation split, Protocol P1: image + prompts only!)
        val_pack = extract_paired_embeddings(model, val_loader, device, amp_dtype, include_text=False)
        val_report = evaluate_zero_shot(
            model,
            val_pack=val_pack,
            test_pack=val_pack,
            prompts=prompts,
            device=device,
            protocol=PROTOCOL_P1,
            fuse_note_weight=0.0,
            n_bootstrap=0,
            seed=seed,
        )
        val_summary = val_report["summary"]
        sel_eval, is_new_best = selector.evaluate_epoch(epoch, val_report)

        epoch_record = {
            "epoch": epoch,
            "train": train_metrics,
            "val_summary": val_summary,
            "selection": sel_eval.to_dict(),
        }
        history.append(epoch_record)
        print(
            f"[Epoch {epoch:02d}/{epochs}] "
            f"loss={train_metrics.get('loss_total', 0):.4f} "
            f"ot={train_metrics.get('loss_ot', 0):.5f} "
            f"cl={train_metrics.get('loss_cl', 0):.4f} | "
            f"val_auc_en={val_summary['auc_en']} val_auc_bn={val_summary['auc_bn']} "
            f"adr003_es_auc={sel_eval.criterion_value} "
            f"floor_ok={sel_eval.constraint_met}"
        )

        if is_new_best:
            save_adapter_or_weights(model, ckpt_dir, method=method)
            best_trainable_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
                if any(k.endswith(n) or k == n for n, p in model.named_parameters() if p.requires_grad)
            }

    # Reload best validation checkpoint strictly before final test evaluation (Sec. 4.4)
    if best_trainable_state:
        model.load_state_dict(best_trainable_state, strict=False)

    test_report: dict[str, Any] | None = None
    test_scores_path: str | None = None
    if not skip_test:
        # Final held-out test set evaluation (evaluated ONCE at the end, strictly Protocol P1)
        val_pack = extract_paired_embeddings(model, val_loader, device, amp_dtype, include_text=False)
        test_pack = extract_paired_embeddings(model, test_loader, device, amp_dtype, include_text=False)
        test_report, test_scores = evaluate_zero_shot(
            model,
            val_pack=val_pack,
            test_pack=test_pack,
            prompts=prompts,
            device=device,
            protocol=PROTOCOL_P1,
            fuse_note_weight=0.0,
            n_bootstrap=n_bootstrap,
            seed=seed,
            return_scores=True,
        )
        saved_csv = save_test_scores_csv(
            out_dir / "test_scores.csv",
            patient_ids=test_pack["patient_id"],
            y_true=test_pack["labels"],
            score_columns={"score_en": test_scores["score_en"], "score_bn": test_scores["score_bn"]},
            attributes=test_pack["attributes"],
        )
        test_scores_path = str(saved_csv)
    telemetry = tracker.finish(model)
    sel_summary = selector.summary_dict()

    summary_payload = {
        "method": method,
        "seed": seed,
        "protocol": protocol,
        "notes_used_at_test": protocol_uses_notes_at_test(protocol),
        "best_epoch": selector.best_epoch,
        "best_val_mean_es_auc": sel_summary["best_val_criterion"],
        "selection_rule": sel_summary,
        "checkpoint_dir": str(ckpt_dir),
        "test_scores_csv": test_scores_path,
        "telemetry": telemetry.to_dict(),
        "history": history,
        "test_report": test_report,
    }
    (out_dir / "results.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    return summary_payload
