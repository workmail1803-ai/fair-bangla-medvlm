"""Generate publication-quality 2-panel Gate G0 figure directly from real R-001/R-002/R-003 outputs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT_PNG = ROOT / "docs/reports/figures/g0_reproduction_chart.png"
OUT_PNG.parent.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 2026]


def main() -> None:
    histories = {}
    test_aucs = []
    race_es_aucs = []
    best_epochs = {}

    for s in SEEDS:
        p = ROOT / f"outputs/stage3/fairclip_repro_hf_clip_race_en_seed{s}/results.json"
        data = json.loads(p.read_text(encoding="utf-8"))
        histories[s] = data["history"]
        best_epochs[s] = int(data["best_epoch"])
        test_aucs.append(float(data["test_report"]["summary"]["auc_en"]) * 100.0)
        race_es_aucs.append(float(data["test_report"]["english_by_attribute"]["race"]["es_auc"]) * 100.0)

    our_auc_m, our_auc_sd = float(np.mean(test_aucs)), float(np.std(test_aucs, ddof=1))
    our_es_m, our_es_sd = float(np.mean(race_es_aucs)), float(np.std(race_es_aucs, ddof=1))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=300)

    # Panel A: Grouped bar chart (R-002 vs R-001 CLIP-FT vs R-001 FairCLIP vs R-003 Ours)
    labels = [
        "Off-the-shelf\nCLIP (R-002)",
        "Pub. CLIP-FT\n(R-001)",
        "Pub. FairCLIP\n(R-001)",
        "Ours: FairCLIP-repro\n3-seed (R-003)",
    ]
    aucs = [50.90, 67.84, 70.24, our_auc_m]
    auc_errs = [0.0, 0.90, 1.26, our_auc_sd]
    es_aucs = [46.94, 61.67, 65.50, our_es_m]
    es_errs = [0.0, 0.63, 2.60, our_es_sd]

    x = np.arange(len(labels))
    w = 0.34
    b1 = ax1.bar(x - w / 2, aucs, w, yerr=auc_errs, capsize=3.5, label="Overall Test AUC (%)", color="#1f4e79", edgecolor="white", linewidth=0.6)
    b2 = ax1.bar(x + w / 2, es_aucs, w, yerr=es_errs, capsize=3.5, label="Race ES-AUC (%)", color="#2e8b57", edgecolor="white", linewidth=0.6)

    for bars, errs in ((b1, auc_errs), (b2, es_errs)):
        for bar, err in zip(bars, errs):
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + err + 0.9,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color="#222222",
            )

    ax1.axhline(70.24 - 2.0, color="#1f4e79", linestyle="--", linewidth=0.9, alpha=0.55, label="G0 AUC floor (68.24%)")
    ax1.axhline(65.50 - 2.0, color="#2e8b57", linestyle=":", linewidth=1.0, alpha=0.65, label="G0 Race ES-AUC floor (63.50%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.3)
    ax1.set_ylim(38, 79)
    ax1.set_ylabel("Score on Test Split, n = 2,000 (%)")
    ax1.set_title("(a) Gate G0 Anchor Comparison (EN, Protocol P1)", fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.25)
    ax1.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92)

    # Panel B: Validation AUC across Epochs 1..10 for all 3 seeds + mean train loss
    epochs = np.arange(1, 11)
    colors = {42: "#c0392b", 123: "#1f4e79", 2026: "#2e8b57"}
    for s in SEEDS:
        val_curve = [ep["val_summary"]["auc_en"] * 100.0 for ep in histories[s]]
        ax2.plot(epochs, val_curve, marker="o", linewidth=1.8, markersize=4.5, color=colors[s], label=f"Seed {s} Val AUC (best ep {best_epochs[s]})")
        be = best_epochs[s]
        ax2.scatter([be], [val_curve[be - 1]], s=95, facecolors="none", edgecolors=colors[s], linewidths=2.0, zorder=5)

    ax2.set_xlabel("Training Epoch (Full Fine-Tuning, 149.6M Params)")
    ax2.set_ylabel("Validation AUC (%)", color="#1f4e79")
    ax2.set_xticks(epochs)
    ax2.set_ylim(56, 74)
    ax2.grid(True, linestyle="--", alpha=0.25)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    mean_loss = np.mean([[ep["train"]["loss_total"] for ep in histories[s]] for s in SEEDS], axis=0)
    ax2_r.plot(epochs, mean_loss, linestyle="--", color="#7f8c8d", linewidth=1.5, marker="s", markersize=3.5, label="Mean Train Loss")
    ax2_r.set_ylabel("Mean Training Contrastive Loss", color="#555555")
    ax2_r.set_ylim(0.0, 3.8)

    ax2.set_title("(b) Full-FT Overfitting & Seed Variance (Motivates LoRA)", fontweight="bold", pad=10)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout(pad=1.4)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    print(f"Saved figure -> {OUT_PNG}")


if __name__ == "__main__":
    main()
