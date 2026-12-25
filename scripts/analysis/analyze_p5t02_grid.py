"""Analyze P5-T02 validation-only 3x3 lambda_OT x lambda_CL grid (ADR-003 selection rule, zero test peeking)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LAMBDAS = [0.01, 0.1, 1.0]


def main() -> None:
    repo = Path(__file__).resolve().parents[2]
    rows = []
    for l_ot in LAMBDAS:
        for l_cl in LAMBDAS:
            run_name = f"grid_ot{l_ot}_cl{l_cl}_hf_clip_r8_both_seed42"
            res_p = repo / "outputs" / "stage3" / run_name / "results.json"
            meta_p = repo / "outputs" / "stage3" / run_name / "run_meta.json"
            if not res_p.exists():
                raise FileNotFoundError(f"Missing P5-T02 grid run: {res_p}")
            d = json.loads(res_p.read_text(encoding="utf-8"))
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            assert d["test_report"] is None, f"Integrity violation: test_report is not None in --no-test run {run_name}!"
            sel = d["selection_rule"]
            best_ep = int(sel["best_epoch"])
            best_hist = next(h for h in d["history"] if int(h["epoch"]) == best_ep)
            vs = best_hist["val_summary"]
            tel = d["telemetry"]
            rows.append(
                {
                    "run_name": run_name,
                    "lambda_ot": l_ot,
                    "lambda_cl": l_cl,
                    "git_commit": meta.get("git_commit_short"),
                    "git_dirty": bool(meta.get("git_dirty")),
                    "best_epoch": best_ep,
                    "val_adr003_es_auc_pct": round(float(sel["best_val_criterion"]) * 100, 2),
                    "val_auc_mean_pct": round(float(sel["best_val_auc_mean"]) * 100, 2),
                    "val_auc_en_pct": round(float(vs["auc_en"]) * 100, 2),
                    "val_auc_bn_pct": round(float(vs["auc_bn"]) * 100, 2),
                    "val_auc_gap_pp": round(float(vs["auc_gap_en_minus_bn"]) * 100, 2),
                    "val_clfr_pct": round(float(vs["clfr_bn_vs_en"]) * 100, 2),
                    "val_fn_flip_pct": round(float(vs["harmful_fn_flip_rate_bn_vs_en"]) * 100, 2),
                    "val_missed_en_per_1k": vs["missed_per_1000_screened_en"],
                    "val_missed_bn_per_1k": vs["missed_per_1000_screened_bn"],
                    "val_kappa": round(float(vs["cross_lingual_kappa"]), 4),
                    "auc_floor_ref_pct": round(float(sel["auc_floor_ref_val"]) * 100, 2) if sel.get("auc_floor_ref_val") else np.nan,
                    "auc_floor_met": bool(sel["constraint_met"]),
                    "gpu_hours": round(float(tel["gpu_hours"]), 4),
                    "peak_vram_mb": round(float(tel["peak_vram_allocated_mb"]), 1),
                    "test_untouched": d["test_report"] is None,
                }
            )

    df = pd.DataFrame(rows)
    # ADR-003 selection: among runs meeting AUC floor (if any), maximize val_adr003_es_auc_pct; fallback to max overall
    feasible = df[df["auc_floor_met"]]
    pool = feasible if len(feasible) > 0 else df
    winner_idx = pool["val_adr003_es_auc_pct"].idxmax()
    df["selected_by_adr003"] = False
    df.loc[winner_idx, "selected_by_adr003"] = True

    df_sorted = df.sort_values(by=["selected_by_adr003", "auc_floor_met", "val_adr003_es_auc_pct"], ascending=[False, False, False])
    out_csv = repo / "docs" / "results" / "p5t02_lambda_grid.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_sorted.to_csv(out_csv, index=False, encoding="utf-8")
    print(f"Wrote {out_csv}\n")
    print(df_sorted[["lambda_ot", "lambda_cl", "best_epoch", "val_adr003_es_auc_pct", "val_auc_en_pct", "val_auc_bn_pct", "val_auc_mean_pct", "auc_floor_met", "val_fn_flip_pct", "val_missed_bn_per_1k", "selected_by_adr003"]].to_string(index=False))

    w = df.loc[winner_idx]
    print(f"\n=== ADR-003 WINNER: lambda_ot={w['lambda_ot']}, lambda_cl={w['lambda_cl']} | val_es_auc={w['val_adr003_es_auc_pct']}% | val_EN={w['val_auc_en_pct']}% | val_BN={w['val_auc_bn_pct']}% | floor_met={w['auc_floor_met']} ===")

    # 3-panel heatmap figure
    plt.rcParams.update({"font.size": 9.5})
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    panels = [
        ("val_adr003_es_auc_pct", "A. ADR-003 Val Mean ES-AUC (% ↑)", "YlGnBu"),
        ("val_auc_bn_pct", "B. Validation Bangla AUC (% ↑)", "YlGn"),
        ("val_auc_en_pct", "C. Validation English AUC (% ↑)", "Blues"),
    ]
    for ax, (col, title, cmap) in zip(axes, panels):
        mat = np.zeros((3, 3))
        floor_mat = np.zeros((3, 3), dtype=bool)
        win_mat = np.zeros((3, 3), dtype=bool)
        for i, l_ot in enumerate(LAMBDAS):
            for j, l_cl in enumerate(LAMBDAS):
                r = df[(df.lambda_ot == l_ot) & (df.lambda_cl == l_cl)].iloc[0]
                mat[i, j] = r[col]
                floor_mat[i, j] = bool(r["auc_floor_met"])
                win_mat[i, j] = bool(r["selected_by_adr003"])
        im = ax.imshow(mat, cmap=cmap, aspect="auto")
        ax.set_xticks(range(3))
        ax.set_xticklabels([str(x) for x in LAMBDAS])
        ax.set_yticks(range(3))
        ax.set_yticklabels([str(x) for x in LAMBDAS])
        ax.set_xlabel(r"$\lambda_{\mathrm{CL}}$ (Cross-Lingual Weight)")
        ax.set_ylabel(r"$\lambda_{\mathrm{OT}}$ (Sinkhorn OT Weight)")
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        mid = 0.5 * (mat.min() + mat.max())
        for i in range(3):
            for j in range(3):
                val = mat[i, j]
                tag = "\n★ WIN" if win_mat[i, j] else ("\n(floor ✓)" if floor_mat[i, j] else "")
                txt_col = "white" if val > mid + 0.15 * (mat.max() - mat.min() + 1e-6) else "#111111"
                ax.text(j, i, f"{val:.2f}%{tag}", ha="center", va="center", color=txt_col, fontweight="bold" if win_mat[i, j] else "normal", fontsize=8.8)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        "Stage 3 Validation-Only Hyperparameter Grid (P5-T02, CLIP ViT-B/16, --no-test | Registry R-009)",
        fontsize=11.0,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_fig = repo / "figures" / "p5t02_lambda_grid.png"
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=220)
    plt.close(fig)
    print(f"Wrote {out_fig}")


if __name__ == "__main__":
    main()
