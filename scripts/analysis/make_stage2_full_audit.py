"""Stage 2 Full Audit Statistics (P4-T06) and Gate G2 Figures (P4-T07) from real R-005 + R-008 outputs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from fair_bangla_vlm.evaluation.metrics import compute_clfr, safe_roc_auc
from fair_bangla_vlm.evaluation.stats import delong_paired_test, holm_bonferroni, mcnemar_paired_test

BACKBONES = [
    ("clip_vit_b16", "CLIP ViT-B/16"),
    ("biomedclip_vit_b16", "BiomedCLIP"),
    ("mclip_xlmr_vit_b32", "M-CLIP XLM-R"),
    ("siglip_i18n_vit_b16", "SigLIP-i18n"),
]


def _diff_in_diff_bootstrap(
    y: np.ndarray,
    s_en: np.ndarray,
    s_tgt: np.ndarray,
    mask_a: np.ndarray,
    mask_ref: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap of DiD = (AUC_en(A) - AUC_tgt(A)) - (AUC_en(ref) - AUC_tgt(ref)).

    Positive DiD means group A suffers a LARGER EN->target AUC drop than reference group ref (H2b).
    """
    rng = np.random.default_rng(seed)
    idx_a = np.where(mask_a)[0]
    idx_r = np.where(mask_ref)[0]

    def _gap(idx: np.ndarray) -> float:
        return safe_roc_auc(y[idx], s_en[idx]) - safe_roc_auc(y[idx], s_tgt[idx])

    gap_a = _gap(idx_a)
    gap_r = _gap(idx_r)
    point = gap_a - gap_r

    diffs = []
    for _ in range(n_boot):
        ba = rng.choice(idx_a, size=len(idx_a), replace=True)
        br = rng.choice(idx_r, size=len(idx_r), replace=True)
        ga = _gap(ba)
        gr = _gap(br)
        if np.isfinite(ga) and np.isfinite(gr):
            diffs.append(ga - gr)
    arr = np.asarray(diffs, dtype=float)
    ci_low, ci_high = np.percentile(arr, [2.5, 97.5]) if len(arr) > 0 else (np.nan, np.nan)
    # Two-sided bootstrap p-value
    p_val = float(2.0 * min(np.mean(arr >= 0.0), np.mean(arr <= 0.0))) if len(arr) > 0 else float("nan")
    p_val = min(1.0, max(1.0 / (len(arr) + 1), p_val)) if np.isfinite(p_val) else float("nan")
    return {
        "gap_group_pp": round(gap_a * 100, 2),
        "gap_ref_pp": round(gap_r * 100, 2),
        "did_pp": round(point * 100, 2),
        "ci_low_pp": round(float(ci_low) * 100, 2),
        "ci_high_pp": round(float(ci_high) * 100, 2),
        "p_raw": round(p_val, 5),
    }


def main() -> None:
    repo = Path(__file__).resolve().parents[2]
    out_dir = repo / "docs" / "results"
    fig_dir = repo / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Unified protocol comparison table (R-005 + R-008)
    proto_rows = []
    delong_p_family: dict[str, float] = {}
    for bb_key, bb_label in BACKBONES:
        r5 = json.loads((repo / f"outputs/stage2/{bb_key}_p1_image_prompt_en_seed42/results.json").read_text(encoding="utf-8"))
        r8 = json.loads((repo / f"outputs/stage2/{bb_key}_p1_image_prompt_en_p3_p4_seed42/results.json").read_text(encoding="utf-8"))

        entries = [
            ("R-005", "P1_zero_shot_EN_vs_BN", r5["p1_image_prompt"]),
            ("R-005", "P2_image_probe_control", r5["secondary"]["p2_image_probe"]),
            ("R-008", "P3_text_only_leakage", r8["secondary"]["p3_text_only_leakage_ceiling"]),
            ("R-008", "P3_image_note_probe_BN", r8["secondary"]["p3_image_note_probe"]),
            ("R-008", "P3_image_note_probe_BNCM", r8["secondary"]["p3_image_note_bn_cm_probe"]),
            ("R-008", "P3_zero_shot_note_fusion", r8["secondary"]["p3_zero_shot_note_fusion"]),
            ("R-008", "P4_translate_test_ZS", r8["secondary"]["p4_translate_test_zero_shot"]),
            ("R-008", "P4_translate_test_probe", r8["secondary"]["p4_translate_test_probe"]),
            ("R-008", "P4_text_only_BT_EN", r8["secondary"]["p4_text_only_bt_en"]),
        ]
        for reg_id, proto_name, rep in entries:
            s = rep["summary"]
            st = rep["statistics"]
            p_dl = float(st["delong_en_vs_bn"]["p_value"])
            p_mc = float(st["mcnemar_en_vs_bn"]["p_value"])
            row_id = f"{bb_key}|{proto_name}"
            if proto_name != "P2_image_probe_control":
                delong_p_family[row_id] = p_dl
            proto_rows.append(
                {
                    "row_id": row_id,
                    "registry_id": reg_id,
                    "backbone": bb_key,
                    "backbone_label": bb_label,
                    "protocol": proto_name,
                    "notes_used_at_test": bool(rep.get("notes_used_at_test", False)),
                    "auc_en_pct": round(s["auc_en"] * 100, 2),
                    "auc_target_pct": round(s["auc_bn"] * 100, 2),
                    "gap_en_minus_target_pp": round(s["auc_gap_en_minus_bn"] * 100, 2),
                    "race_es_en_pct": round(rep["english_by_attribute"]["race"]["es_auc"] * 100, 2),
                    "race_es_target_pct": round(rep["bangla_by_attribute"]["race"]["es_auc"] * 100, 2),
                    "clfr_pct": round(s["clfr_bn_vs_en"] * 100, 2),
                    "fn_flip_pct": round(s["harmful_fn_flip_rate_bn_vs_en"] * 100, 2),
                    "kappa": round(s["cross_lingual_kappa"], 4),
                    "missed_en_per_1k": s["missed_per_1000_screened_en"],
                    "missed_target_per_1k": s["missed_per_1000_screened_bn"],
                    "delong_p_raw": p_dl,
                    "mcnemar_p_raw": p_mc,
                }
            )

        # Also include P1 EN vs BN-CM row from R-005 multi-condition
        mc = r5["p1_multi_condition"]
        p_dl_cm = float(mc["statistics_vs_reference"]["bn_cm"]["delong_en_vs_bn"]["p_value"])
        p_mc_cm = float(mc["statistics_vs_reference"]["bn_cm"]["mcnemar_en_vs_bn"]["p_value"])
        row_id = f"{bb_key}|P1_zero_shot_EN_vs_BNCM"
        delong_p_family[row_id] = p_dl_cm
        proto_rows.append(
            {
                "row_id": row_id,
                "registry_id": "R-005",
                "backbone": bb_key,
                "backbone_label": bb_label,
                "protocol": "P1_zero_shot_EN_vs_BNCM",
                "notes_used_at_test": False,
                "auc_en_pct": round(mc["summary_by_condition"]["en"]["auc"] * 100, 2),
                "auc_target_pct": round(mc["summary_by_condition"]["bn_cm"]["auc"] * 100, 2),
                "gap_en_minus_target_pp": round(mc["summary_by_condition"]["bn_cm"]["auc_gap_vs_ref"] * 100, 2),
                "race_es_en_pct": round(mc["conditions"]["en"]["by_attribute"]["race"]["es_auc"] * 100, 2),
                "race_es_target_pct": round(mc["conditions"]["bn_cm"]["by_attribute"]["race"]["es_auc"] * 100, 2),
                "clfr_pct": round(mc["summary_by_condition"]["bn_cm"]["clfr_vs_ref"] * 100, 2),
                "fn_flip_pct": round(mc["summary_by_condition"]["bn_cm"]["harmful_fn_flip_rate"] * 100, 2),
                "kappa": np.nan,
                "missed_en_per_1k": mc["summary_by_condition"]["en"]["missed_per_1000_screened"],
                "missed_target_per_1k": mc["summary_by_condition"]["bn_cm"]["missed_per_1000_screened"],
                "delong_p_raw": p_dl_cm,
                "mcnemar_p_raw": p_mc_cm,
            }
        )

    holm_adj = holm_bonferroni(delong_p_family)
    for row in proto_rows:
        row["delong_p_holm"] = holm_adj.get(row["row_id"], np.nan)
    df_proto = pd.DataFrame(proto_rows).drop(columns=["row_id"])
    df_proto.to_csv(out_dir / "stage2_protocol_comparison.csv", index=False, encoding="utf-8")
    print(f"Wrote {out_dir / 'stage2_protocol_comparison.csv'} ({len(df_proto)} rows)")

    # 2. Subgroup Difference-in-Differences (H2b) + per-subgroup CLFR across P1 (EN->BN) and P3 Image+Note (EN->BN)
    did_rows = []
    did_pvals: dict[str, float] = {}
    subgroup_clfr_rows = []

    comparisons = [
        ("race", "asian", "white"),
        ("race", "black", "white"),
        ("gender", "female", "male"),
    ]
    for bb_key, bb_label in BACKBONES:
        # P1 scores from R-005, P3 image+note scores from R-008
        r5 = json.loads((repo / f"outputs/stage2/{bb_key}_p1_image_prompt_en_seed42/results.json").read_text(encoding="utf-8"))
        r8 = json.loads((repo / f"outputs/stage2/{bb_key}_p1_image_prompt_en_p3_p4_seed42/results.json").read_text(encoding="utf-8"))
        df_p1 = pd.read_csv(repo / f"outputs/stage2/{bb_key}_p1_image_prompt_en_seed42/test_scores.csv")
        df_p3 = pd.read_csv(repo / f"outputs/stage2/{bb_key}_p1_image_prompt_en_p3_p4_seed42/test_scores_p3_image_note_probe.csv")

        for proto_tag, df_sc, rep_obj in (
            ("P1_zero_shot", df_p1, r5["p1_image_prompt"]),
            ("P3_image_note_probe", df_p3, r8["secondary"]["p3_image_note_probe"]),
        ):
            y = df_sc["y"].to_numpy(dtype=int)
            s_en = df_sc["score_en"].to_numpy(dtype=float)
            s_bn = df_sc["score_bn"].to_numpy(dtype=float)
            th_en = float(rep_obj["summary"]["threshold_en"])
            th_bn = float(rep_obj["summary"]["threshold_bn"])
            pred_en = (s_en >= th_en).astype(int)
            pred_bn = (s_bn >= th_bn).astype(int)

            # Per-subgroup CLFR for heatmap
            for attr, grp in [("race", "asian"), ("race", "black"), ("race", "white"), ("gender", "female"), ("gender", "male")]:
                m = df_sc[attr].astype(str).str.lower().to_numpy() == grp
                cl = compute_clfr(pred_en[m], pred_bn[m], y_true=y[m])
                subgroup_clfr_rows.append(
                    {
                        "backbone": bb_key,
                        "backbone_label": bb_label,
                        "protocol": proto_tag,
                        "subgroup": f"{attr}={grp}",
                        "n": int(m.sum()),
                        "n_pos": int(y[m].sum()),
                        "auc_en_pct": round(safe_roc_auc(y[m], s_en[m]) * 100, 2),
                        "auc_bn_pct": round(safe_roc_auc(y[m], s_bn[m]) * 100, 2),
                        "gap_pp": round((safe_roc_auc(y[m], s_en[m]) - safe_roc_auc(y[m], s_bn[m])) * 100, 2),
                        "clfr_pct": round(cl["clfr"] * 100, 2),
                        "fn_flip_pct": round(cl["harmful_fn_flip_rate"] * 100, 2),
                    }
                )

            # Difference-in-Differences bootstrap (H2b)
            for attr, grp, ref in comparisons:
                m_g = df_sc[attr].astype(str).str.lower().to_numpy() == grp
                m_r = df_sc[attr].astype(str).str.lower().to_numpy() == ref
                res = _diff_in_diff_bootstrap(y, s_en, s_bn, m_g, m_r, n_boot=1000, seed=42)
                key = f"{bb_key}|{proto_tag}|{attr}:{grp}_vs_{ref}"
                did_pvals[key] = res["p_raw"]
                did_rows.append(
                    {
                        "key": key,
                        "backbone": bb_key,
                        "backbone_label": bb_label,
                        "protocol": proto_tag,
                        "attribute": attr,
                        "group": grp,
                        "reference": ref,
                        **res,
                    }
                )

    did_holm = holm_bonferroni(did_pvals)
    for r in did_rows:
        r["p_holm"] = round(float(did_holm[r["key"]]), 5)
    df_did = pd.DataFrame(did_rows).drop(columns=["key"])
    df_did.to_csv(out_dir / "stage2_subgroup_diff_in_diff.csv", index=False, encoding="utf-8")
    df_sub = pd.DataFrame(subgroup_clfr_rows)
    df_sub.to_csv(out_dir / "stage2_subgroup_clfr.csv", index=False, encoding="utf-8")
    print(f"Wrote {out_dir / 'stage2_subgroup_diff_in_diff.csv'} ({len(df_did)} rows)")
    print(f"Wrote {out_dir / 'stage2_subgroup_clfr.csv'} ({len(df_sub)} rows)")

    # 3. Figure A: Complete P1 -> P2 -> P3 -> P4 Protocol Comparison across 4 backbones
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.2), gridspec_kw={"width_ratios": [1.25, 1.0]})

    x = np.arange(len(BACKBONES))
    w = 0.16
    bb_labels = [lbl for _, lbl in BACKBONES]

    def _vals(proto: str, col: str) -> np.ndarray:
        return np.array([df_proto[(df_proto.backbone == k) & (df_proto.protocol == proto)].iloc[0][col] for k, _ in BACKBONES])

    p2_v = _vals("P2_image_probe_control", "auc_en_pct")
    p3_en = _vals("P3_image_note_probe_BN", "auc_en_pct")
    p3_bn = _vals("P3_image_note_probe_BN", "auc_target_pct")
    p3_cm = _vals("P3_image_note_probe_BNCM", "auc_target_pct")
    p4_bt = _vals("P4_translate_test_probe", "auc_target_pct")

    bars_list = [
        (ax1.bar(x - 2 * w, p2_v, w, label="P2 Image-Only (Control)", color="#546e7a"), p2_v),
        (ax1.bar(x - 1 * w, p3_en, w, label="P3 Image + EN Note", color="#1f4e79"), p3_en),
        (ax1.bar(x + 0 * w, p3_bn, w, label="P3 Image + BN Note", color="#c0392b"), p3_bn),
        (ax1.bar(x + 1 * w, p3_cm, w, label="P3 Image + BN-CM Note", color="#d9822b"), p3_cm),
        (ax1.bar(x + 2 * w, p4_bt, w, label="P4 Translate-Test (BT-EN)", color="#2e7d32"), p4_bt),
    ]
    for bars, vals in bars_list:
        for bar, val in zip(bars, vals):
            ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.7, f"{val:.1f}", ha="center", va="bottom", fontsize=7.0)

    ax1.set_xticks(x)
    ax1.set_xticklabels(bb_labels)
    ax1.set_ylabel("Glaucoma Test AUC (%)")
    ax1.set_ylim(55, 89)
    ax1.set_title("A. Adding Bangla Notes Hurts Below Image-Only (P2); P4 Partially Rescues", fontsize=9.8, fontweight="bold")
    ax1.legend(loc="upper center", ncol=3, frameon=False, fontsize=7.6)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    # Panel B: Text-Only Leakage Ceiling (ZERO retinal image!) EN vs BN vs BT-EN
    t_en = _vals("P3_text_only_leakage", "auc_en_pct")
    t_bn = _vals("P3_text_only_leakage", "auc_target_pct")
    t_bt = _vals("P4_text_only_BT_EN", "auc_target_pct")
    w2 = 0.25
    tb1 = ax2.bar(x - w2, t_en, w2, label="Text-Only (EN Notes)", color="#1f4e79")
    tb2 = ax2.bar(x, t_bn, w2, label="Text-Only (BN Notes)", color="#c0392b")
    tb3 = ax2.bar(x + w2, t_bt, w2, label="Text-Only (BT-EN)", color="#2e7d32")
    ax2.axhline(50.0, color="#666666", linestyle="--", linewidth=1.0, label="Chance (50%)")
    for bars in (tb1, tb2, tb3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)

    ax2.set_xticks(x)
    ax2.set_xticklabels(bb_labels)
    ax2.set_ylabel("Text-Only Test AUC (%) — Zero Image!")
    ax2.set_ylim(42, 85)
    ax2.set_title("B. P3 Text-Only Leakage Ceiling: EN 72–76% vs BN ~50–53%", fontsize=9.8, fontweight="bold")
    ax2.legend(loc="upper right", frameon=False, fontsize=7.8)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)

    fig.suptitle(
        "Stage 2 Protocols P2, P3 (Leakage Ceiling & Note Fusion), and P4 (Translate-Test) | n=2,000 Real Test (R-005, R-008)",
        fontsize=11.0,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(fig_dir / "stage2_p1_to_p4_protocols.png", dpi=220)
    plt.close(fig)
    print(f"Wrote {fig_dir / 'stage2_p1_to_p4_protocols.png'}")

    # 4. Figure B: Cross-Lingual Flip Rate (CLFR %) & Harmful FN-Flip Heatmap across Subgroups (P4-T07)
    sub_order = ["race=asian", "race=black", "race=white", "gender=female", "gender=male"]
    sub_pretty = ["Asian\n(n=158)", "Black\n(n=307)", "White\n(n=1,535)", "Female\n(n=1,073)", "Male\n(n=927)"]

    fig, (hx1, hx2) = plt.subplots(1, 2, figsize=(13.6, 4.6))
    for ax, proto_tag, metric_col, title in [
        (hx1, "P3_image_note_probe", "clfr_pct", "A. P3 Image+Note EN→BN Decision Flip Rate (CLFR %)"),
        (hx2, "P3_image_note_probe", "fn_flip_pct", "B. P3 Image+Note EN→BN Harmful FN-Flip Rate (%)"),
    ]:
        mat = np.zeros((len(BACKBONES), len(sub_order)))
        for i, (bb_k, _) in enumerate(BACKBONES):
            for j, sg in enumerate(sub_order):
                mat[i, j] = df_sub[(df_sub.backbone == bb_k) & (df_sub.protocol == proto_tag) & (df_sub.subgroup == sg)].iloc[0][metric_col]
        im = ax.imshow(mat, cmap="YlOrRd", aspect="auto", vmin=0, vmax=max(35.0, float(mat.max()) + 2.0))
        ax.set_xticks(np.arange(len(sub_order)))
        ax.set_xticklabels(sub_pretty, fontsize=8.5)
        ax.set_yticks(np.arange(len(BACKBONES)))
        ax.set_yticklabels(bb_labels, fontsize=9.0)
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                txt_col = "white" if val > 24.0 else "#1a1a1a"
                ax.text(j, i, f"{val:.1f}%", ha="center", va="center", color=txt_col, fontweight="bold", fontsize=8.8)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        "Stage 2 Subgroup Decision Instability Under Language Shift (Harvard-FairVLMed Test, n=2,000 | R-008)",
        fontsize=11.0,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(fig_dir / "stage2_flip_heatmap.png", dpi=220)
    plt.close(fig)
    print(f"Wrote {fig_dir / 'stage2_flip_heatmap.png'}")

    # Print key H2b DiD highlights
    print("\n=== H2b Difference-in-Differences Highlights (EN->BN gap_group - gap_ref) ===")
    print(df_did[df_did["p_raw"] < 0.10].to_string(index=False))


if __name__ == "__main__":
    main()
