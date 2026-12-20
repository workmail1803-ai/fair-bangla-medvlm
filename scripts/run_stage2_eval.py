"""CLI entrypoint for Stage 2: Paired English vs Bangla Fairness Evaluation (Zero-Shot & Linear Probe)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fair_bangla_vlm.data.fairvlmed import (
    PairedFairVLMedDataset,
    generate_synthetic_pilot_dataset,
    load_fairvlmed_manifest,
)
from fair_bangla_vlm.evaluation.runner import (
    evaluate_linear_probe,
    evaluate_zero_shot,
    extract_paired_embeddings,
)
from fair_bangla_vlm.models.vlm_wrapper import UnifiedCLIPWrapper
from fair_bangla_vlm.utils.config import load_config
from fair_bangla_vlm.utils.seed import seed_everything
from fair_bangla_vlm.utils.telemetry import GPUTelemetryTracker, resolve_amp_dtype, resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 2: Measure accuracy & fairness shift (EN -> BN).")
    parser.add_argument("--config", type=str, default="configs/stage2_eval.yaml")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--manifest", type=str, default=None)
    parser.add_argument("--backbone", type=str, default=None, help="Run only one named backbone from config.")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    s2 = cfg["stage2"]
    seed = args.seed if args.seed is not None else cfg["project"]["seed"]
    seed_everything(seed)

    device = resolve_device(cfg["hardware"]["device"])
    amp_dtype = resolve_amp_dtype(cfg["hardware"]["precision"], device)

    if args.smoke_test:
        data_dir, manifest_path = generate_synthetic_pilot_dataset(
            Path(cfg["paths"]["processed_dir"]) / "smoke_pilot",
            n_train=64,
            n_val=32,
            n_test=32,
            seed=seed,
        )
        df = load_fairvlmed_manifest(data_dir, manifest_path)
        n_boot = 100
    else:
        data_dir = Path(args.data_dir or cfg["paths"]["raw_data_dir"])
        manifest_path = Path(args.manifest or Path(cfg["paths"]["processed_dir"]) / "fairvlmed_paired_en_bn.csv")
        df = load_fairvlmed_manifest(data_dir, manifest_path)
        n_boot = int(s2["bootstrap_resamples"])

    backbones = s2["backbones"]
    if args.backbone:
        backbones = [b for b in backbones if b["name"] == args.backbone]
        if not backbones:
            raise ValueError(f"Backbone '{args.backbone}' not found in {args.config}")

    out_dir = Path(s2["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    for b_cfg in backbones:
        print(f"\n[Stage 2] Evaluating backbone: {b_cfg['name']} ({b_cfg['model_id']}) on {device}")
        tracker = GPUTelemetryTracker(device)
        tracker.start()

        model = UnifiedCLIPWrapper(
            backend=b_cfg["backend"],
            model_id=b_cfg["model_id"],
            pretrained=b_cfg.get("pretrained"),
            gradient_checkpointing=False,
            image_size=cfg["dataset"]["image_size"],
        ).to(device)

        bs = int(s2["batch_size"])
        nw = int(cfg["hardware"]["num_workers"])
        pm = bool(cfg["hardware"]["pin_memory"] and device.type == "cuda")

        tr_loader = DataLoader(PairedFairVLMedDataset(df, data_dir, model.image_transform, "training"), batch_size=bs, num_workers=nw, pin_memory=pm)
        va_loader = DataLoader(PairedFairVLMedDataset(df, data_dir, model.image_transform, "validation"), batch_size=bs, num_workers=nw, pin_memory=pm)
        te_loader = DataLoader(PairedFairVLMedDataset(df, data_dir, model.image_transform, "test"), batch_size=bs, num_workers=nw, pin_memory=pm)

        tr_pack = extract_paired_embeddings(model, tr_loader, device, amp_dtype)
        va_pack = extract_paired_embeddings(model, va_loader, device, amp_dtype)
        te_pack = extract_paired_embeddings(model, te_loader, device, amp_dtype)

        zs_report = evaluate_zero_shot(
            model, va_pack, te_pack, s2["prompts"], device, n_bootstrap=n_boot, seed=seed
        )
        lp_report = evaluate_linear_probe(
            tr_pack, va_pack, te_pack,
            c_values=s2["linear_probe"]["c_values"],
            max_iter=s2["linear_probe"]["max_iter"],
            n_bootstrap=n_boot,
            seed=seed,
        )

        telemetry = tracker.finish(model)
        payload = {
            "backbone": b_cfg,
            "seed": seed,
            "telemetry": telemetry.to_dict(),
            "zero_shot": zs_report,
            "linear_probe": lp_report,
        }
        out_path = out_dir / f"{b_cfg['name']}_seed{seed}.json"
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[Stage 2] Saved -> {out_path}")
        print(f"  Zero-shot summary:    {zs_report['summary']}")
        print(f"  Linear-probe summary: {lp_report['summary']}")
        print(f"  Peak VRAM (MB):       {telemetry.peak_vram_allocated_mb}")


if __name__ == "__main__":
    main()
