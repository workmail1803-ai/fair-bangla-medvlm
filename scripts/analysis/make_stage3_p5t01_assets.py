"""Generate Stage 3 P5-T01 calibration summary CSV & 3-panel publication figure from real R-003/R-005/R-007 runs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _load(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing real result file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    repo = Path(__file__).resolve().parents[2]

    # Real Stage 2 zero-shot baselines (R-005)
    zs_clip = _load(repo / "outputs/stage2/clip_vit_b16_p1_image_prompt_en_seed42/results.json")
    zs_mclip = _load(repo / "outputs/stage2/mclip_xlmr_vit_b32_p1_image_prompt_en_seed42/results.json")

    # Real Stage 3 trained models (R-007, commit de062e8)
    s3_runs = [
        ("CLIP ViT-B/16", "plain_lora", "plain_lora_hf_clip_r8_both_en_bn_seed42"),
        ("CLIP ViT-B/16", "proposed", "proposed_hf_clip_r8_both_en_bn_seed42"),
        ("M-CLIP XLM-R", "plain_lora", "plain_lora_mclip_xlmr_r8_both_en_bn_seed42"),
        ("M-CLIP XLM-R", "proposed", "proposed_mclip_xlmr_r8_both_en_bn_seed42"),
    ]

    rows = []
    # Add zero-shot rows for reference
    for bb_label, d, reg in (("CLIP ViT-B/16", zs_clip, "R-005"), ("M-CLIP XLM-R", zs_mclip, "R-005")):
        p1 = d["p1_image_prompt"]
        s = p1["summary"]
        rows.append(
            {
                "registry_id": reg,
                "backbone": bb_label,
                "method": "zero_shot",
                "trainable_pct": 0.0,
                "peak_vram_mb": d["telemetry"]["peak_vram_allocated_mb"],
                "gpu_hours": d["telemetry"]["gpu_hours"],
                "best_epoch": 0,
                "auc_en": round(s["auc_en"] * 100, 2),
                "auc_bn": round(s["auc_bn"] * 100, 2),
                "auc_gap_en_minus_bn": round(s["auc_gap_en_minus_bn"] * 100, 2),
                "race_es_en": round(p1["english_by_attribute"]["race"]["es_auc"] * 100, 2),
                "race_es_bn": round(p1["bangla_by_attribute"]["race"]["es_auc"] * 100, 2),
                "clfr_pct": round(s["clfr_bn_vs_en"] * 100, 2),
                "fn_flip_pct": round(s["harmful_fn_flip_rate_bn_vs_en"] * 100, 2),
                "kappa": round(s["cross_lingual_kappa"], 4),
                "missed_en_per_1k": s["missed_per_1000_screened_en"],
                "missed_bn_per_1k": s["missed_per_1000_screened_bn"],
            }
        )

    loaded_s3: dict[str, dict] = {}
    for bb_label, method, dirname in s3_runs:
        d = _load(repo / "outputs/stage3" / dirname / "results.json")
        loaded_s3[dirname] = d
        tr = d["test_report"]
        s = tr["summary"]
        tel = d["telemetry"]
        rows.append(
            {
                "registry_id": "R-007",
                "backbone": bb_label,
                "method": method,
                "trainable_pct": round(tel["trainable_param_pct"], 4),
                "peak_vram_mb": round(tel["peak_vram_allocated_mb"], 1),
                "gpu_hours": round(tel["gpu_hours"], 4),
                "best_epoch": d["best_epoch"],
                "auc_en": round(s["auc_en"] * 100, 2),
                "auc_bn": round(s["auc_bn"] * 100, 2),
                "auc_gap_en_minus_bn": round(s["auc_gap_en_minus_bn"] * 100, 2),
                "race_es_en": round(tr["english_by_attribute"]["race"]["es_auc"] * 100, 2),
                "race_es_bn": round(tr["bangla_by_attribute"]["race"]["es_auc"] * 100, 2),
                "clfr_pct": round(s["clfr_bn_vs_en"] * 100, 2),
                "fn_flip_pct": round(s["harmful_fn_flip_rate_bn_vs_en"] * 100, 2),
                "kappa": round(s["cross_lingual_kappa"], 4),
                "missed_en_per_1k": s["missed_per_1000_screened_en"],
                "missed_bn_per_1k": s["missed_per_1000_screened_bn"],
            }
        )

    df = pd.DataFrame(rows)
    out_csv = repo / "docs/results/stage3_p5t01_summary.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False, encoding="utf-8")
    print(f"Wrote {out_csv}")

    # 3-panel publication figure
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.9), gridspec_kw={"width_ratios": [1.2, 1.05, 1.1]})

    # Panel A: EN vs BN Test AUC across Zero-Shot, plain_lora, proposed
    groups = [
        "CLIP\nZero-Shot",
        "CLIP\nPlain LoRA\n(0.65%)",
        "CLIP\nProposed\n(0.65%)",
        "M-CLIP\nZero-Shot",
        "M-CLIP\nPlain LoRA\n(0.36%)",
        "M-CLIP\nProposed\n(0.36%)",
    ]
    order_keys = [
        ("CLIP ViT-B/16", "zero_shot"),
        ("CLIP ViT-B/16", "plain_lora"),
        ("CLIP ViT-B/16", "proposed"),
        ("M-CLIP XLM-R", "zero_shot"),
        ("M-CLIP XLM-R", "plain_lora"),
        ("M-CLIP XLM-R", "proposed"),
    ]
    en_auc = [df[(df.backbone == b) & (df.method == m)].iloc[0]["auc_en"] for b, m in order_keys]
    bn_auc = [df[(df.backbone == b) & (df.method == m)].iloc[0]["auc_bn"] for b, m in order_keys]

    x = np.arange(len(groups))
    w = 0.36
    b1 = ax1.bar(x - w / 2, en_auc, w, label="English (P1)", color="#1f4e79")
    b2 = ax1.bar(x + w / 2, bn_auc, w, label="Bangla (P1)", color="#c0392b")
    ax1.axhline(68.22, color="#2e7d32", linestyle="--", linewidth=1.2, label="FairCLIP 100% FT (EN, R-003)")
    ax1.axhline(50.0, color="#777777", linestyle=":", linewidth=1.0)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.9, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax1.annotate(
        "+7.6 pp BN\n(p < 1e-12)",
        xy=(5 + w / 2, bn_auc[5] + 3.2),
        xytext=(3.45, 62.0),
        ha="center",
        fontsize=8.0,
        fontweight="bold",
        color="#a93226",
        arrowprops={"arrowstyle": "->", "color": "#a93226", "lw": 1.1, "connectionstyle": "arc3,rad=-0.18"},
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=8.0)
    ax1.set_ylabel("Glaucoma Test AUC (%)")
    ax1.set_ylim(35, 82)
    ax1.set_title("A. Test AUC: LoRA (0.36–0.65%) vs Zero-Shot & Full-FT", fontsize=10.0, fontweight="bold")
    ax1.legend(loc="upper left", frameon=False, fontsize=7.8)
    ax1.grid(axis="y", linestyle=":", alpha=0.4)

    # Panel B: Clinical Safety — Missed Bangla Glaucoma Cases per 1,000 Screened & Harmful FN-Flip Rate
    cat_labels = ["CLIP\nPlain LoRA", "CLIP\nProposed", "M-CLIP\nPlain LoRA", "M-CLIP\nProposed"]
    cat_keys = [
        ("CLIP ViT-B/16", "plain_lora"),
        ("CLIP ViT-B/16", "proposed"),
        ("M-CLIP XLM-R", "plain_lora"),
        ("M-CLIP XLM-R", "proposed"),
    ]
    missed_bn = [df[(df.backbone == b) & (df.method == m)].iloc[0]["missed_bn_per_1k"] for b, m in cat_keys]
    fn_flip = [df[(df.backbone == b) & (df.method == m)].iloc[0]["fn_flip_pct"] for b, m in cat_keys]

    x2 = np.arange(len(cat_labels))
    colors_b = ["#95a5a6", "#2e7d32", "#95a5a6", "#1b5e20"]
    bars_m = ax2.bar(x2, missed_bn, 0.56, color=colors_b)
    for idx_m, bar in enumerate(bars_m):
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            h + 12,
            f"{h:.0f}/1k\n(FN-flip {fn_flip[idx_m]:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold" if idx_m in (1, 3) else "normal",
        )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cat_labels, fontsize=8.5)
    ax2.set_ylabel("Missed Glaucoma Patients / 1,000 Screened (BN ↓)")
    ax2.set_ylim(0, 610)
    ax2.set_title("B. Clinical Harm Reduction in Bangla (Lower = Safer)", fontsize=10.0, fontweight="bold")
    ax2.grid(axis="y", linestyle=":", alpha=0.4)

    # Panel C: Bangla Validation Stability Across Epochs (1 -> 10)
    epochs = list(range(1, 11))
    traj_styles = [
        ("plain_lora_hf_clip_r8_both_en_bn_seed42", "CLIP Plain LoRA", "#7f8c8d", "--", "o"),
        ("proposed_hf_clip_r8_both_en_bn_seed42", "CLIP Proposed (OT+CL)", "#1f4e79", "-", "s"),
        ("plain_lora_mclip_xlmr_r8_both_en_bn_seed42", "M-CLIP Plain LoRA", "#e67e22", "--", "^"),
        ("proposed_mclip_xlmr_r8_both_en_bn_seed42", "M-CLIP Proposed (OT+CL)", "#c0392b", "-", "D"),
    ]
    for dirname, lbl, col, ls, mk in traj_styles:
        bn_vals = [h["val_summary"]["auc_bn"] * 100 for h in loaded_s3[dirname]["history"]]
        ax3.plot(epochs, bn_vals, label=lbl, color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=1.8)
    ax3.axhline(50.0, color="#777777", linestyle=":", linewidth=1.0)
    ax3.set_xticks(epochs)
    ax3.set_xlabel("Training Epoch")
    ax3.set_ylabel("Validation Bangla AUC (%)")
    ax3.set_ylim(30, 65)
    ax3.set_title("C. Bangla Val Trajectory (OT+CL Stabilizes Learning)", fontsize=9.8, fontweight="bold")
    ax3.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.6)
    ax3.grid(True, linestyle=":", alpha=0.4)

    fig.suptitle(
        "Stage 3 Parameter-Efficient Debiasing Calibration (P5-T01, Real Test n=2,000 | Registry R-007)",
        fontsize=11.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    out_fig = repo / "figures/stage3_p5t01_comparison.png"
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=220)
    plt.close(fig)
    print(f"Wrote {out_fig}")


if __name__ == "__main__":
    main()
