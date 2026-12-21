"""Generate Stage 2 (P1 + P2) CSV summary and publication figure from real R-005 results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BACKBONES = [
    ("clip_vit_b16", "CLIP ViT-B/16"),
    ("biomedclip_vit_b16", "BiomedCLIP\n(PubMedBERT)"),
    ("mclip_xlmr_vit_b32", "M-CLIP\n(XLM-R)"),
    ("siglip_i18n_vit_b16", "SigLIP-i18n\n(256px)"),
]


def main() -> None:
    repo = Path(__file__).resolve().parents[2]
    rows = []
    for key, label in BACKBONES:
        res_p = repo / "outputs" / "stage2" / f"{key}_p1_image_prompt_en_seed42" / "results.json"
        meta_p = repo / "outputs" / "stage2" / f"{key}_p1_image_prompt_en_seed42" / "run_meta.json"
        if not res_p.exists():
            raise FileNotFoundError(f"Missing real Stage 2 result: {res_p}")
        d = json.loads(res_p.read_text(encoding="utf-8"))
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        p1 = d["p1_image_prompt"]
        mc = d["p1_multi_condition"]
        p2 = d["secondary"]["p2_image_probe"]
        s = p1["summary"]
        m = mc["summary_by_condition"]
        ci_en = p1["statistics"]["bootstrap_auc_en_95ci"]
        ci_bn = p1["statistics"]["bootstrap_auc_bn_95ci"]
        ci_cm = mc["statistics_vs_reference"]["bn_cm"]["bootstrap_auc_bn_95ci"]
        rows.append(
            {
                "registry_id": "R-005",
                "backbone": key,
                "label": label.replace("\n", " "),
                "git_commit": meta.get("git_commit_short"),
                "p1_en_auc": round(s["auc_en"] * 100, 2),
                "p1_en_ci_low": round(ci_en["ci_low"] * 100, 2),
                "p1_en_ci_high": round(ci_en["ci_high"] * 100, 2),
                "p1_bn_auc": round(s["auc_bn"] * 100, 2),
                "p1_bn_ci_low": round(ci_bn["ci_low"] * 100, 2),
                "p1_bn_ci_high": round(ci_bn["ci_high"] * 100, 2),
                "p1_bncm_auc": round(m["bn_cm"]["auc"] * 100, 2),
                "p1_bncm_ci_low": round(ci_cm["ci_low"] * 100, 2),
                "p1_bncm_ci_high": round(ci_cm["ci_high"] * 100, 2),
                "p1_en_minus_bn_pp": round(s["auc_gap_en_minus_bn"] * 100, 2),
                "delong_p_en_vs_bn": p1["statistics"]["delong_en_vs_bn"]["p_value"],
                "delong_p_en_vs_bncm": mc["statistics_vs_reference"]["bn_cm"]["delong_en_vs_bn"]["p_value"],
                "p1_race_es_en": round(p1["english_by_attribute"]["race"]["es_auc"] * 100, 2),
                "p1_race_es_bn": round(p1["bangla_by_attribute"]["race"]["es_auc"] * 100, 2),
                "p1_race_es_bncm": round(mc["conditions"]["bn_cm"]["by_attribute"]["race"]["es_auc"] * 100, 2),
                "p1_clfr_bn_pct": round(s["clfr_bn_vs_en"] * 100, 2),
                "p1_fn_flip_bn_pct": round(s["harmful_fn_flip_rate_bn_vs_en"] * 100, 2),
                "p1_missed_en_per_1k": s["missed_per_1000_screened_en"],
                "p1_missed_bn_per_1k": s["missed_per_1000_screened_bn"],
                "p1_missed_bncm_per_1k": m["bn_cm"]["missed_per_1000_screened"],
                "p2_probe_auc": round(p2["summary"]["auc_en"] * 100, 2),
                "p2_probe_race_es": round(p2["english_by_attribute"]["race"]["es_auc"] * 100, 2),
                "p2_probe_missed_per_1k": p2["summary"]["missed_per_1000_screened_en"],
                "p2_race_asian": round(p2["english_by_attribute"]["race"]["group_auc"]["asian"] * 100, 2),
                "p2_race_black": round(p2["english_by_attribute"]["race"]["group_auc"]["black"] * 100, 2),
                "p2_race_white": round(p2["english_by_attribute"]["race"]["group_auc"]["white"] * 100, 2),
                "biomed_p1_en_asian": round(p1["english_by_attribute"]["race"]["group_auc"]["asian"] * 100, 2),
                "biomed_p1_en_black": round(p1["english_by_attribute"]["race"]["group_auc"]["black"] * 100, 2),
                "biomed_p1_en_white": round(p1["english_by_attribute"]["race"]["group_auc"]["white"] * 100, 2),
                "biomed_p1_bn_asian": round(p1["bangla_by_attribute"]["race"]["group_auc"]["asian"] * 100, 2),
                "biomed_p1_bn_black": round(p1["bangla_by_attribute"]["race"]["group_auc"]["black"] * 100, 2),
                "biomed_p1_bn_white": round(p1["bangla_by_attribute"]["race"]["group_auc"]["white"] * 100, 2),
                "biomed_p1_cm_asian": round(mc["conditions"]["bn_cm"]["by_attribute"]["race"]["group_auc"]["asian"] * 100, 2),
                "biomed_p1_cm_black": round(mc["conditions"]["bn_cm"]["by_attribute"]["race"]["group_auc"]["black"] * 100, 2),
                "biomed_p1_cm_white": round(mc["conditions"]["bn_cm"]["by_attribute"]["race"]["group_auc"]["white"] * 100, 2),
            }
        )

    csv_dir = repo / "docs" / "results"
    csv_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    csv_path = csv_dir / "stage2_p1_p2_summary.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8")
    print(f"Wrote {csv_path}")

    # Build clean 2-panel figure
    plt.rcParams.update({"font.size": 9.8, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"width_ratios": [1.3, 1.05]})

    x = np.arange(len(BACKBONES))
    w = 0.20
    labels = [lbl for _, lbl in BACKBONES]

    en_vals = df["p1_en_auc"].to_numpy()
    bn_vals = df["p1_bn_auc"].to_numpy()
    cm_vals = df["p1_bncm_auc"].to_numpy()
    p2_vals = df["p2_probe_auc"].to_numpy()

    en_err = np.vstack([en_vals - df["p1_en_ci_low"].to_numpy(), df["p1_en_ci_high"].to_numpy() - en_vals])
    bn_err = np.vstack([bn_vals - df["p1_bn_ci_low"].to_numpy(), df["p1_bn_ci_high"].to_numpy() - bn_vals])
    cm_err = np.vstack([cm_vals - df["p1_bncm_ci_low"].to_numpy(), df["p1_bncm_ci_high"].to_numpy() - cm_vals])

    b1 = ax1.bar(x - 1.5 * w, en_vals, w, yerr=en_err, capsize=3, label="P1 Zero-Shot (EN)", color="#1f4e79")
    b2 = ax1.bar(x - 0.5 * w, bn_vals, w, yerr=bn_err, capsize=3, label="P1 Zero-Shot (BN)", color="#c0392b")
    b3 = ax1.bar(x + 0.5 * w, cm_vals, w, yerr=cm_err, capsize=3, label="P1 Zero-Shot (BN-CM)", color="#d9822b")
    b4 = ax1.bar(x + 1.5 * w, p2_vals, w, label="P2 Image Probe (Control)", color="#2e7d32", alpha=0.88)

    ax1.axhline(50.0, color="#666666", linestyle="--", linewidth=1.0, alpha=0.8, label="Chance (50%)")
    for bars, top_err in ((b1, en_err[1]), (b2, bn_err[1]), (b3, cm_err[1]), (b4, np.zeros(len(BACKBONES)))):
        for idx_b, bar in enumerate(bars):
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + top_err[idx_b] + 0.9,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
            )

    ax1.annotate(
        "-10.2 pp\n(p=1e-6)",
        xy=(1 - 0.5 * w, bn_vals[1] + bn_err[1][1] + 4.2),
        xytext=(1 - 0.55 * w, 65.5),
        ha="center",
        fontsize=8.2,
        fontweight="bold",
        color="#a93226",
        arrowprops={"arrowstyle": "->", "color": "#a93226", "lw": 1.1},
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Glaucoma Screening Test AUC (%)")
    ax1.set_ylim(30, 91)
    ax1.set_title("A. Vision Features (P2) vs Zero-Shot Language Shift (P1, n=2,000)", fontsize=10.2, fontweight="bold")
    ax1.legend(loc="upper left", ncol=2, frameon=False, fontsize=8.2)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    # Panel B: BiomedCLIP per-race subgroup shift (EN -> BN -> BN-CM vs P2 control)
    bio = df[df["backbone"] == "biomedclip_vit_b16"].iloc[0]
    races = ["Asian\n(n=158)", "Black\n(n=307)", "White\n(n=1,535)"]
    y_pos = np.arange(len(races))
    en_r = [bio["biomed_p1_en_asian"], bio["biomed_p1_en_black"], bio["biomed_p1_en_white"]]
    bn_r = [bio["biomed_p1_bn_asian"], bio["biomed_p1_bn_black"], bio["biomed_p1_bn_white"]]
    cm_r = [bio["biomed_p1_cm_asian"], bio["biomed_p1_cm_black"], bio["biomed_p1_cm_white"]]
    p2_r = [bio["p2_race_asian"], bio["p2_race_black"], bio["p2_race_white"]]

    for i in range(len(races)):
        ax2.plot([bn_r[i], en_r[i]], [y_pos[i], y_pos[i]], color="#c0392b", linewidth=2.6, alpha=0.85)
        ax2.plot([en_r[i], p2_r[i]], [y_pos[i], y_pos[i]], color="#888888", linewidth=1.2, linestyle=":", alpha=0.7)
        delta = bn_r[i] - en_r[i]
        ax2.text(
            0.5 * (bn_r[i] + en_r[i]),
            y_pos[i] + 0.16,
            f"{delta:+.1f} pp",
            ha="center",
            fontsize=8.6,
            fontweight="bold",
            color="#a93226",
        )

    ax2.scatter(bn_r, y_pos, s=90, color="#c0392b", zorder=4, label="BiomedCLIP P1 (Bangla)")
    ax2.scatter(cm_r, y_pos - 0.14, s=75, color="#d9822b", marker="s", zorder=5, label="BiomedCLIP P1 (BN-CM Rescue)")
    ax2.scatter(en_r, y_pos, s=90, color="#1f4e79", zorder=4, label="BiomedCLIP P1 (English)")
    ax2.scatter(p2_r, y_pos, s=90, color="#2e7d32", marker="D", zorder=4, label="BiomedCLIP P2 (Image Probe)")
    ax2.axvline(50.0, color="#666666", linestyle="--", linewidth=1.0, alpha=0.75)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(races)
    ax2.set_xlabel("Subgroup Test AUC (%)")
    ax2.set_xlim(38, 84)
    ax2.set_ylim(-0.95, 2.55)
    ax2.set_title("B. BiomedCLIP Race Subgroups: Same Eye, Only Language Changes", fontsize=10.2, fontweight="bold")
    ax2.legend(loc="lower center", ncol=2, frameon=True, facecolor="white", framealpha=0.95, fontsize=7.9)
    ax2.grid(axis="x", linestyle=":", alpha=0.45)

    fig.suptitle(
        "Stage 2 Cross-Lingual Audit (Harvard-FairVLMed Real Test Set, n=2,000 | Registry R-005)",
        fontsize=11.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    fig_dir = repo / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_path = fig_dir / "stage2_p1_p2_audit.png"
    fig.savefig(fig_path, dpi=220)
    plt.close(fig)
    print(f"Wrote {fig_path}")


if __name__ == "__main__":
    main()
