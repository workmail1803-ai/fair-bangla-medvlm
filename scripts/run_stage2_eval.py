"""CLI entrypoint for Stage 2: Paired English vs Bangla Fairness Evaluation (Protocols P1, P2, P3)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fair_bangla_vlm.data.fairvlmed import (
    PairedFairVLMedDataset,
    generate_synthetic_pilot_dataset,
    load_fairvlmed_manifest,
)
from fair_bangla_vlm.evaluation.prompts import load_prompts
from fair_bangla_vlm.evaluation.runner import (
    PROTOCOL_P1,
    PROTOCOL_P2,
    PROTOCOL_P3,
    PROTOCOL_P4,
    VALID_PROTOCOLS,
    evaluate_linear_probe,
    evaluate_multi_condition_zero_shot,
    evaluate_translate_test_zero_shot,
    evaluate_zero_shot,
    extract_paired_embeddings,
    protocol_uses_notes_at_test,
)
from fair_bangla_vlm.evaluation.stats import save_test_scores_csv
from fair_bangla_vlm.models.vlm_wrapper import UnifiedCLIPWrapper
from fair_bangla_vlm.utils.config import load_config
from fair_bangla_vlm.utils.provenance import resolve_run_dir, write_run_meta
from fair_bangla_vlm.utils.seed import seed_everything
from fair_bangla_vlm.utils.telemetry import GPUTelemetryTracker, resolve_amp_dtype, resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 2: Measure accuracy & fairness shift (EN -> BN).")
    parser.add_argument("--config", type=str, default="configs/stage2_eval.yaml")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--manifest", type=str, default=None)
    parser.add_argument("--backbone", type=str, default=None, help="Run only one named backbone from config.")
    parser.add_argument("--protocol", type=str, default=None, choices=list(VALID_PROTOCOLS))
    parser.add_argument("--en-prompt-key", type=str, default="en", help="Prompt key from prompts.yaml for EN (e.g., en | en_fairclip).")
    parser.add_argument(
        "--extra-conditions",
        type=str,
        default="bn_cm",
        help="Comma-separated extra prompt conditions from prompts.yaml for multi-condition P1 (default: bn_cm; pass '' to disable).",
    )
    parser.add_argument(
        "--secondary-protocols",
        nargs="*",
        default=None,
        choices=list(VALID_PROTOCOLS),
        help="Explicit list of secondary protocols to run (e.g., p2_image_probe). Overrides config when provided.",
    )
    parser.add_argument("--no-secondary", action="store_true", help="Run primary protocol only (skip P2/P3).")
    parser.add_argument("--run-suffix", type=str, default="", help="Optional run directory suffix (e.g. 'p3_p4') to preserve prior runs.")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    s2 = cfg["stage2"]
    eval_cfg = cfg.get("evaluation", {})
    primary_protocol = args.protocol or eval_cfg.get("primary_protocol", PROTOCOL_P1)
    if args.no_secondary:
        secondary_protocols = []
    elif args.secondary_protocols is not None:
        secondary_protocols = list(args.secondary_protocols)
    else:
        secondary_protocols = list(eval_cfg.get("secondary_protocols", [PROTOCOL_P2, PROTOCOL_P3]))
    p3_weight = float(eval_cfg.get("p3_fuse_note_weight", 0.35))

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
        default_manifest = Path(cfg["paths"]["processed_dir"]) / "fairvlmed_paired_en_bn.csv"
        manifest_path = Path(args.manifest) if args.manifest else (default_manifest if default_manifest.exists() else data_dir / "data_summary.csv")
        df = load_fairvlmed_manifest(data_dir, manifest_path if manifest_path.exists() else None)
        n_boot = int(s2["bootstrap_resamples"])

    backbones = s2["backbones"]
    if args.backbone:
        backbones = [b for b in backbones if b["name"] == args.backbone]
        if not backbones:
            raise ValueError(f"Backbone '{args.backbone}' not found in {args.config}")

    out_dir = Path(s2["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    need_p3 = (primary_protocol == PROTOCOL_P3) or (PROTOCOL_P3 in secondary_protocols)
    need_p4 = (primary_protocol == PROTOCOL_P4) or (PROTOCOL_P4 in secondary_protocols)
    need_text = need_p3 or need_p4

    extra_conds = [c.strip() for c in str(args.extra_conditions or "").split(",") if c.strip()]
    cond_keys = [args.en_prompt_key, "bn", *[c for c in extra_conds if c not in (args.en_prompt_key, "bn")]]
    loaded_prompts = load_prompts(
        prompts_cfg=s2.get("prompts"),
        prompts_file=s2.get("prompts_file"),
        conditions=cond_keys,
    )
    prompts = {
        "en": loaded_prompts[args.en_prompt_key],
        "bn": loaded_prompts["bn"],
    }
    multi_prompts = {"en": loaded_prompts[args.en_prompt_key], "bn": loaded_prompts["bn"]}
    for c in extra_conds:
        if c in loaded_prompts and c not in multi_prompts:
            multi_prompts[c] = loaded_prompts[c]

    for b_cfg in backbones:
        print(f"\n[Stage 2] Evaluating backbone: {b_cfg['name']} ({b_cfg['model_id']}) | primary={primary_protocol} on {device}")
        tracker = GPUTelemetryTracker(device)
        tracker.start()

        model = UnifiedCLIPWrapper(
            backend=b_cfg["backend"],
            model_id=b_cfg["model_id"],
            pretrained=b_cfg.get("pretrained"),
            gradient_checkpointing=False,
            image_size=cfg["dataset"]["image_size"],
            scoring=b_cfg.get("scoring", "auto"),
        ).to(device)

        bs = int(s2["batch_size"])
        nw = int(cfg["hardware"]["num_workers"])
        pm = bool(cfg["hardware"]["pin_memory"] and device.type == "cuda")

        req_cols_list = ["note_en"]
        extra_text_cols: list[str] = []
        if need_text:
            req_cols_list.append("note_bn")
            if "note_bn_cm" in df.columns and need_p3:
                req_cols_list.append("note_bn_cm")
                extra_text_cols.append("note_bn_cm")
            if need_p4:
                req_cols_list.append("note_bt_en")
                extra_text_cols.append("note_bt_en")
        req_cols = tuple(req_cols_list)
        extra_text_tuple = tuple(extra_text_cols)

        va_loader = DataLoader(PairedFairVLMedDataset(df, data_dir, model.image_transform, "validation", required_note_cols=req_cols), batch_size=bs, num_workers=nw, pin_memory=pm)
        te_loader = DataLoader(PairedFairVLMedDataset(df, data_dir, model.image_transform, "test", required_note_cols=req_cols), batch_size=bs, num_workers=nw, pin_memory=pm)
        va_pack = extract_paired_embeddings(model, va_loader, device, amp_dtype, include_text=need_text, extra_text_cols=extra_text_tuple)
        te_pack = extract_paired_embeddings(model, te_loader, device, amp_dtype, include_text=need_text, extra_text_cols=extra_text_tuple)

        need_train = (primary_protocol in (PROTOCOL_P2, PROTOCOL_P3, PROTOCOL_P4)) or any(
            p in (PROTOCOL_P2, PROTOCOL_P3, PROTOCOL_P4) for p in secondary_protocols
        )
        tr_pack = None
        if need_train:
            tr_loader = DataLoader(PairedFairVLMedDataset(df, data_dir, model.image_transform, "training", required_note_cols=req_cols), batch_size=bs, num_workers=nw, pin_memory=pm)
            tr_pack = extract_paired_embeddings(model, tr_loader, device, amp_dtype, include_text=need_text, extra_text_cols=extra_text_tuple)

        # Primary protocol evaluation (default P1: image + prompts, zero note leakage)
        p1_report, p1_scores = evaluate_zero_shot(
            model, va_pack, te_pack, prompts, device,
            protocol=PROTOCOL_P1, fuse_note_weight=0.0, n_bootstrap=n_boot, seed=seed,
            return_scores=True,
        )
        p1_multi_report = None
        p1_multi_scores: dict[str, Any] = {}
        if len(multi_prompts) > 2:
            p1_multi_report, p1_multi_scores = evaluate_multi_condition_zero_shot(
                model, va_pack, te_pack, multi_prompts, device,
                protocol=PROTOCOL_P1, fuse_note_weight=0.0, reference_condition="en",
                n_bootstrap=n_boot, seed=seed, return_scores=True,
            )

        secondary_results: dict[str, Any] = {}
        secondary_scores: dict[str, dict[str, Any]] = {}
        if PROTOCOL_P2 in secondary_protocols and tr_pack is not None:
            p2_rep, p2_sc = evaluate_linear_probe(
                tr_pack, va_pack, te_pack,
                mode="image_only",
                c_values=s2["linear_probe"]["c_values"],
                max_iter=s2["linear_probe"]["max_iter"],
                n_bootstrap=n_boot,
                seed=seed,
                return_scores=True,
            )
            secondary_results["p2_image_probe"] = p2_rep
            secondary_scores["p2_image_probe"] = p2_sc
        if PROTOCOL_P3 in secondary_protocols and tr_pack is not None:
            p3z_rep, p3z_sc = evaluate_zero_shot(
                model, va_pack, te_pack, prompts, device,
                protocol=PROTOCOL_P3, fuse_note_weight=p3_weight, n_bootstrap=n_boot, seed=seed,
                return_scores=True,
            )
            secondary_results["p3_zero_shot_note_fusion"] = p3z_rep
            secondary_scores["p3_zero_shot_note_fusion"] = p3z_sc
            p3l_rep, p3l_sc = evaluate_linear_probe(
                tr_pack, va_pack, te_pack,
                mode="image_note",
                c_values=s2["linear_probe"]["c_values"],
                max_iter=s2["linear_probe"]["max_iter"],
                n_bootstrap=n_boot,
                seed=seed,
                return_scores=True,
            )
            secondary_results["p3_image_note_probe"] = p3l_rep
            secondary_scores["p3_image_note_probe"] = p3l_sc
            p3t_rep, p3t_sc = evaluate_linear_probe(
                tr_pack, va_pack, te_pack,
                mode="text_only",
                c_values=s2["linear_probe"]["c_values"],
                max_iter=s2["linear_probe"]["max_iter"],
                n_bootstrap=n_boot,
                seed=seed,
                return_scores=True,
            )
            secondary_results["p3_text_only_leakage_ceiling"] = p3t_rep
            secondary_scores["p3_text_only_leakage_ceiling"] = p3t_sc
            if "txt_bn_cm_emb" in te_pack:
                p3cm_rep, p3cm_sc = evaluate_linear_probe(
                    tr_pack, va_pack, te_pack,
                    mode="image_note_bn_cm",
                    c_values=s2["linear_probe"]["c_values"],
                    max_iter=s2["linear_probe"]["max_iter"],
                    n_bootstrap=n_boot,
                    seed=seed,
                    return_scores=True,
                )
                secondary_results["p3_image_note_bn_cm_probe"] = p3cm_rep
                secondary_scores["p3_image_note_bn_cm_probe"] = p3cm_sc
        if PROTOCOL_P4 in secondary_protocols and tr_pack is not None and "txt_bt_en_emb" in te_pack:
            p4z_rep, p4z_sc = evaluate_translate_test_zero_shot(
                model, va_pack, te_pack, prompts["en"], device,
                fuse_note_weight=p3_weight, n_bootstrap=n_boot, seed=seed, return_scores=True,
            )
            secondary_results["p4_translate_test_zero_shot"] = p4z_rep
            secondary_scores["p4_translate_test_zero_shot"] = p4z_sc
            p4l_rep, p4l_sc = evaluate_linear_probe(
                tr_pack, va_pack, te_pack,
                mode="image_note_bt_en",
                c_values=s2["linear_probe"]["c_values"],
                max_iter=s2["linear_probe"]["max_iter"],
                n_bootstrap=n_boot,
                seed=seed,
                return_scores=True,
            )
            secondary_results["p4_translate_test_probe"] = p4l_rep
            secondary_scores["p4_translate_test_probe"] = p4l_sc
            p4t_rep, p4t_sc = evaluate_linear_probe(
                tr_pack, va_pack, te_pack,
                mode="text_only_bt_en",
                c_values=s2["linear_probe"]["c_values"],
                max_iter=s2["linear_probe"]["max_iter"],
                n_bootstrap=n_boot,
                seed=seed,
                return_scores=True,
            )
            secondary_results["p4_text_only_bt_en"] = p4t_rep
            secondary_scores["p4_text_only_bt_en"] = p4t_sc

        telemetry = tracker.finish(model)
        suffix_str = f"_{args.run_suffix.strip()}" if args.run_suffix.strip() else ""
        run_dir = resolve_run_dir(
            cfg["paths"]["output_dir"],
            "stage2",
            f"{b_cfg['name']}_{primary_protocol}_{args.en_prompt_key}{suffix_str}_seed{seed}",
            smoke_test=bool(args.smoke_test),
        )
        score_cols = {"score_en": p1_scores["score_en"], "score_bn": p1_scores["score_bn"]}
        for extra_k, extra_arr in p1_multi_scores.items():
            if extra_k not in ("en", "bn"):
                score_cols[f"score_{extra_k}"] = extra_arr
        scores_csv = save_test_scores_csv(
            run_dir / "test_scores.csv",
            patient_ids=te_pack["patient_id"],
            y_true=te_pack["labels"],
            score_columns=score_cols,
            attributes=te_pack["attributes"],
        )
        for sec_name, sec_sc in secondary_scores.items():
            save_test_scores_csv(
                run_dir / f"test_scores_{sec_name}.csv",
                patient_ids=te_pack["patient_id"],
                y_true=te_pack["labels"],
                score_columns={"score_en": sec_sc["score_en"], "score_bn": sec_sc["score_bn"]},
                attributes=te_pack["attributes"],
            )
        payload = {
            "backbone": b_cfg,
            "seed": seed,
            "protocol": primary_protocol,
            "en_prompt_key": args.en_prompt_key,
            "prompt_conditions": list(multi_prompts.keys()),
            "notes_used_at_test": protocol_uses_notes_at_test(primary_protocol),
            "test_scores_csv": str(scores_csv),
            "telemetry": telemetry.to_dict(),
            "p1_image_prompt": p1_report,
            "p1_multi_condition": p1_multi_report,
            "secondary": secondary_results,
        }
        out_path = run_dir / "results.json"
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        write_run_meta(
            run_dir=run_dir,
            stage="stage2",
            resolved_config=cfg,
            seed=seed,
            smoke_test=bool(args.smoke_test),
            manifest_path=manifest_path if manifest_path.exists() else None,
            extra={"backbone": b_cfg["name"], "protocol": primary_protocol, "en_prompt_key": args.en_prompt_key},
        )
        print(f"[Stage 2] Saved -> {out_path}")
        print(f"  P1 (image+prompt, no notes): {p1_report['summary']}")
        if p1_multi_report is not None:
            print(f"  P1 Multi-Condition ({list(multi_prompts.keys())}): {p1_multi_report.get('summary_by_condition')}")
        for sec_k, sec_v in secondary_results.items():
            print(f"  Secondary {sec_k}: {sec_v['summary']}")
        print(f"  Peak VRAM (MB): {telemetry.peak_vram_allocated_mb}")


if __name__ == "__main__":
    main()
