"""CLI entrypoint for Stage 3: LoRA + Sinkhorn OT + Cross-Lingual Consistency Training on Colab GPU."""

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
from fair_bangla_vlm.data.samplers import GroupStratifiedBatchSampler
from fair_bangla_vlm.evaluation.prompts import load_prompts
from fair_bangla_vlm.evaluation.runner import extract_paired_embeddings
from fair_bangla_vlm.explainability.probes import run_embedding_leakage_probes
from fair_bangla_vlm.losses.objectives import Stage3Objective
from fair_bangla_vlm.models.lora_adapter import configure_trainable_model
from fair_bangla_vlm.models.vlm_wrapper import UnifiedCLIPWrapper
from fair_bangla_vlm.training.selection import load_reference_val_auc
from fair_bangla_vlm.training.trainer import train_stage3
from fair_bangla_vlm.utils.config import load_config
from fair_bangla_vlm.utils.provenance import resolve_run_dir, write_run_meta
from fair_bangla_vlm.utils.seed import seed_everything
from fair_bangla_vlm.utils.telemetry import count_parameters, resolve_amp_dtype, resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 3: Parameter-Efficient Debiasing (LoRA + OT + CL).")
    parser.add_argument("--config", type=str, default="configs/stage3_lora_ot.yaml")
    parser.add_argument("--data-dir", type=str, default=None, help="Harvard-FairVLMed root directory.")
    parser.add_argument("--manifest", type=str, default=None, help="Stage 1 paired EN/BN CSV manifest.")
    parser.add_argument(
        "--method",
        type=str,
        default=None,
        choices=[
            "proposed",
            "plain_lora",
            "full_ft",
            "fairclip_repro",
            "fairclip_plus",
            "gr_lora",
            "fair_lora",
            "mi_lora",
            "no_ot",
            "no_cl",
        ],
    )
    parser.add_argument(
        "--fairclip-attribute",
        type=str,
        default=None,
        choices=["race", "gender", "ethnicity", "language"],
        help="Single protected attribute optimized by fairclip_repro (ADR-005).",
    )
    parser.add_argument("--backend", type=str, default=None, choices=["hf_clip", "open_clip"])
    parser.add_argument("--model-id", type=str, default=None)
    parser.add_argument("--pretrained", type=str, default=None)
    parser.add_argument("--rank", type=int, default=None)
    parser.add_argument("--placement", type=str, default=None, choices=["both", "vision_only", "text_only"])
    parser.add_argument("--lambda-ot", type=float, default=None)
    parser.add_argument("--lambda-cl", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--plain-lora-run-dir", type=str, default=None, help="Reference plain_lora run dir for ADR-003 AUC floor.")
    parser.add_argument("--auc-floor-ref-val", type=float, default=None, help="Explicit plain_lora val AUC on [0,1] for ADR-003 floor.")
    parser.add_argument("--no-test", action="store_true", help="Skip held-out test split (for validation-only tuning, e.g. P5-T02).")
    parser.add_argument("--run-explainability", action="store_true")
    parser.add_argument("--smoke-test", action="store_true", help="Run a fast end-to-end GPU verification test.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    s3 = cfg["stage3"]

    seed = args.seed if args.seed is not None else int(cfg["project"]["seed"])
    seed_everything(seed)
    device = resolve_device(cfg["hardware"]["device"])

    method = args.method or s3["method"]
    backend = args.backend or s3["backbone"]["backend"]
    model_id = args.model_id or s3["backbone"]["model_id"]
    pretrained = args.pretrained if args.pretrained is not None else s3["backbone"].get("pretrained")
    rank = args.rank if args.rank is not None else int(s3["lora"]["rank"])
    placement = args.placement or s3["lora"]["placement"]
    lambda_ot = args.lambda_ot if args.lambda_ot is not None else float(s3["loss"]["lambda_ot"])
    lambda_cl = args.lambda_cl if args.lambda_cl is not None else float(s3["loss"]["lambda_cl"])

    train_cfg = dict(s3["training"])
    if args.epochs is not None:
        train_cfg["epochs"] = args.epochs
    if args.batch_size is not None:
        train_cfg["batch_size"] = args.batch_size

    if args.smoke_test:
        data_dir, manifest_path = generate_synthetic_pilot_dataset(
            Path(cfg["paths"]["processed_dir"]) / "smoke_pilot",
            n_train=64,
            n_val=24,
            n_test=24,
            seed=seed,
        )
        df = load_fairvlmed_manifest(data_dir, manifest_path)
        train_cfg["epochs"] = args.epochs or 2
        train_cfg["batch_size"] = args.batch_size or 16
        train_cfg["grad_accum_steps"] = 1
        n_boot = 100
    else:
        data_dir = Path(args.data_dir or cfg["paths"]["raw_data_dir"])
        manifest_path = Path(args.manifest or Path(cfg["paths"]["processed_dir"]) / "fairvlmed_paired_en_bn.csv")
        df = load_fairvlmed_manifest(data_dir, manifest_path)
        n_boot = 1000

    print(f"[Stage 3] Device={device} | Method={method} | Backbone={backend}:{model_id} | LoRA r={rank} ({placement})")

    wrapper = UnifiedCLIPWrapper(
        backend=backend,
        model_id=model_id,
        pretrained=pretrained,
        gradient_checkpointing=bool(cfg["hardware"]["gradient_checkpointing"]),
        image_size=int(cfg["dataset"]["image_size"]),
    )
    wrapper, targets = configure_trainable_model(
        wrapper,
        method=method,
        rank=rank,
        alpha=int(s3["lora"]["alpha"]),
        dropout=float(s3["lora"]["dropout"]),
        placement=placement,
    )
    wrapper = wrapper.to(device)
    total_p, train_p, pct = count_parameters(wrapper)
    print(f"[Stage 3] Parameters: trainable={train_p:,} / total={total_p:,} ({pct:.4f}%) | LoRA targets={len(targets)}")

    fairclip_attribute = args.fairclip_attribute or str(s3["loss"].get("fairclip_attribute", "race"))
    objective = Stage3Objective(
        method=method,
        lambda_ot=lambda_ot,
        lambda_cl=lambda_cl,
        sinkhorn_blur=float(s3["loss"]["sinkhorn_blur"]),
        sinkhorn_scaling=float(s3["loss"]["sinkhorn_scaling"]),
        sinkhorn_iters=int(s3["loss"]["sinkhorn_iters"]),
        min_group_size=int(s3["loss"]["min_group_size"]),
        variance_weight=float(s3["loss"]["variance_weight"]),
        mi_weight=float(s3["loss"]["mi_weight"]),
        embed_dim=wrapper.embed_dim,
        fairclip_attribute=fairclip_attribute,
    ).to(device)

    bs = int(train_cfg["batch_size"])
    nw = int(cfg["hardware"]["num_workers"])
    pm = bool(cfg["hardware"]["pin_memory"] and device.type == "cuda")

    req_cols = ("note_en",) if method == "fairclip_repro" else ("note_en", "note_bn")
    tr_ds = PairedFairVLMedDataset(df, data_dir, wrapper.image_transform, "training", required_note_cols=req_cols)
    use_stratified = bool(train_cfg.get("stratified_sampler", method in ("proposed", "no_cl", "fairclip_plus", "fairclip_repro")))
    strat_attr = fairclip_attribute if method == "fairclip_repro" else str(train_cfg.get("stratified_attribute", "race"))
    strat_min = int(train_cfg.get("stratified_min_per_group", 4))
    if use_stratified and strat_attr in tr_ds.df.columns:
        unique_valid = [g for g in tr_ds.df[strat_attr].astype(str).str.strip().unique() if g.lower() not in ("unknown", "nan", "")]
        eff_min = min(strat_min, max(1, bs // max(1, len(unique_valid))))
        batch_sampler = GroupStratifiedBatchSampler(
            tr_ds.df[strat_attr].tolist(),
            batch_size=bs,
            min_per_group=eff_min,
            seed=seed,
        )
        tr_loader = DataLoader(tr_ds, batch_sampler=batch_sampler, num_workers=nw, pin_memory=pm)
    else:
        tr_loader = DataLoader(tr_ds, batch_size=bs, shuffle=True, num_workers=nw, pin_memory=pm, drop_last=False)
    va_loader = DataLoader(PairedFairVLMedDataset(df, data_dir, wrapper.image_transform, "validation", required_note_cols=req_cols), batch_size=bs, shuffle=False, num_workers=nw, pin_memory=pm)
    te_loader = DataLoader(PairedFairVLMedDataset(df, data_dir, wrapper.image_transform, "test", required_note_cols=req_cols), batch_size=bs, shuffle=False, num_workers=nw, pin_memory=pm)

    run_name = args.run_name or f"{method}_{backend}_r{rank}_{placement}_en_bn_seed{seed}"
    run_dir = resolve_run_dir(
        train_cfg["save_dir"],
        "stage3",
        run_name,
        smoke_test=bool(args.smoke_test),
    )
    meta_manifest = manifest_path if manifest_path.exists() else (data_dir / "data_summary.csv")
    write_run_meta(
        run_dir=run_dir,
        stage="stage3",
        resolved_config=cfg,
        seed=seed,
        smoke_test=bool(args.smoke_test),
        manifest_path=meta_manifest if meta_manifest.exists() else None,
        extra={
            "method": method,
            "backend": backend,
            "model_id": model_id,
            "rank": rank,
            "placement": placement,
            "lambda_ot": lambda_ot,
            "lambda_cl": lambda_cl,
            "fairclip_attribute": fairclip_attribute if method == "fairclip_repro" else None,
        },
    )

    auc_floor_ref_val = args.auc_floor_ref_val
    if auc_floor_ref_val is None and args.plain_lora_run_dir:
        auc_floor_ref_val = load_reference_val_auc(args.plain_lora_run_dir)

    if method == "fairclip_repro":
        prompts = load_prompts(prompts_cfg=s3.get("prompts"), conditions=["en", "bn"])
    else:
        prompts = load_prompts(
            prompts_cfg=s3.get("prompts"),
            prompts_file=s3.get("prompts_file"),
            conditions=["en", "bn"],
        )

    results = train_stage3(
        model=wrapper,
        objective=objective,
        train_loader=tr_loader,
        val_loader=va_loader,
        test_loader=te_loader,
        prompts=prompts,
        cfg_train=train_cfg,
        ot_attributes=list(s3["loss"]["ot_attributes"]),
        method=method,
        device=device,
        precision=str(cfg["hardware"]["precision"]),
        run_dir=run_dir,
        seed=seed,
        n_bootstrap=n_boot,
        auc_floor_ref_val=auc_floor_ref_val,
        skip_test=args.no_test,
    )

    if args.run_explainability:
        amp_dtype = resolve_amp_dtype(str(cfg["hardware"]["precision"]), device)
        tr_pack = extract_paired_embeddings(wrapper, tr_loader, device, amp_dtype)
        te_pack = extract_paired_embeddings(wrapper, te_loader, device, amp_dtype)
        probe_res = run_embedding_leakage_probes(tr_pack, te_pack, seed=seed)
        (run_dir / "embedding_probes.json").write_text(json.dumps(probe_res, indent=2), encoding="utf-8")
        print(f"[Stage 3] Embedding leakage probes: {json.dumps(probe_res, indent=2)}")

    if results["test_report"] is not None:
        print("\n[Stage 3] Final Test Summary:")
        print(json.dumps(results["test_report"]["summary"], indent=2))
    else:
        print("\n[Stage 3] Validation-only run (--no-test): test split untouched.")
    print("[Stage 3] Selection Rule Summary:")
    print(json.dumps(results["selection_rule"], indent=2))
    print("[Stage 3] GPU Telemetry:")
    print(json.dumps(results["telemetry"], indent=2))


if __name__ == "__main__":
    main()
