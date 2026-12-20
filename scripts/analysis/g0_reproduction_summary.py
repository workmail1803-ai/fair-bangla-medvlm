"""Reproducible 3-seed aggregation and Gate G0 audit for FairCLIP reproduction (P2-T03 / P2-T04).

Reads outputs/stage3/fairclip_repro_hf_clip_race_en_seed{42,123,2026}/{results.json,run_meta.json,test_scores.csv}
and compares directly against R-001 (published FairCLIP CVPR 2024 Table 3) and R-002 (off-the-shelf CLIP).
Also computes FairCLIP-exact ES-AUC excluding `unknown` groups (per ADR-005) from test_scores.csv.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from fair_bangla_vlm.evaluation.metrics import compute_group_fairness_metrics
from fair_bangla_vlm.evaluation.stats import (
    delong_paired_test,
    paired_bootstrap_delta_auc,
    paired_bootstrap_delta_es_auc,
)

SEEDS = [42, 123, 2026]
ROOT = Path(__file__).resolve().parents[2]
RUN_DIRS = [ROOT / f"outputs/stage3/fairclip_repro_hf_clip_race_en_seed{s}" for s in SEEDS]
R002_CSV = ROOT / "outputs/stage2/clip_vit_b16_p1_image_prompt_en_fairclip_seed42/test_scores.csv"

PUBLISHED_R001 = {
    "clip_ft_race": {"auc": 67.84, "auc_sd": 0.90, "es_auc": 61.67, "es_auc_sd": 0.63, "dpd": 15.35, "deodds": 15.11},
    "fairclip_race": {"auc": 70.24, "auc_sd": 1.26, "es_auc": 65.50, "es_auc_sd": 2.60, "dpd": 6.07, "deodds": 10.50},
    "fairclip_gender": {"auc": 69.76, "auc_sd": 2.49, "es_auc": 65.39, "es_auc_sd": 2.39, "dpd": 0.84, "deodds": 2.97},
    "fairclip_ethnicity": {"auc": 69.30, "auc_sd": 1.87, "es_auc": 63.33, "es_auc_sd": 0.25, "dpd": 9.12, "deodds": 14.30},
    "fairclip_language": {"auc": 70.08, "auc_sd": 1.14, "es_auc": 62.31, "es_auc_sd": 0.96, "dpd": 7.34, "deodds": 17.15},
}


def mean_sd(vals: list[float], scale: float = 100.0) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=float) * scale
    return float(arr.mean()), float(arr.std(ddof=1)) if len(arr) > 1 else 0.0


def main() -> None:
    per_seed = []
    for s, rd in zip(SEEDS, RUN_DIRS):
        res = json.loads((rd / "results.json").read_text(encoding="utf-8"))
        meta = json.loads((rd / "run_meta.json").read_text(encoding="utf-8"))
        df = pd.read_csv(rd / "test_scores.csv")

        # Also compute FairCLIP-exact ES-AUC excluding `unknown` (matching FairCLIP/src/modules.py)
        # and at threshold 0.5 vs Youden-J val threshold
        fairclip_excl_unknown = {}
        y_col = "y" if "y" in df.columns else "y_true"
        y = df[y_col].to_numpy(dtype=int)
        sc = df["score_en"].to_numpy(dtype=float)
        thr = float(res["test_report"]["summary"]["threshold_en"])
        for attr in ("race", "gender", "ethnicity", "language"):
            groups = df[attr].astype(str).str.strip().str.lower().to_numpy()
            mask = (groups != "unknown") & (groups != "nan") & (groups != "")
            m_excl = compute_group_fairness_metrics(y[mask], sc[mask], groups[mask], threshold=thr)
            m_excl_05 = compute_group_fairness_metrics(y[mask], sc[mask], groups[mask], threshold=0.5)
            fairclip_excl_unknown[attr] = {
                "es_auc_excl_unknown": m_excl["es_auc"],
                "dpd_excl_unknown_youden": m_excl["dpd"],
                "deodds_excl_unknown_youden": m_excl["deodds"],
                "dpd_excl_unknown_t05": m_excl_05["dpd"],
                "deodds_excl_unknown_t05": m_excl_05["deodds"],
                "group_auc_excl_unknown": m_excl["group_auc"],
            }

        per_seed.append(
            {
                "seed": s,
                "git_commit": meta["git_commit_short"],
                "git_dirty": meta["git_dirty"],
                "manifest_sha256": meta["manifest_sha256"],
                "best_epoch": res["best_epoch"],
                "best_val_auc": res["selection_rule"]["best_val_auc_mean"],
                "best_val_criterion": res["selection_rule"]["best_val_criterion"],
                "gpu_hours": res["telemetry"]["gpu_hours"],
                "elapsed_seconds": res["telemetry"]["elapsed_seconds"],
                "peak_vram_mb": res["telemetry"]["peak_vram_allocated_mb"],
                "test_summary": res["test_report"]["summary"],
                "test_ci_en": res["test_report"]["statistics"]["bootstrap_auc_en_95ci"],
                "by_attr": res["test_report"]["english_by_attribute"],
                "fairclip_excl_unknown": fairclip_excl_unknown,
                "scores_df": df,
            }
        )

    print("=== PER-SEED SUMMARY (EN, Protocol P1, Real Test n=2,000) ===")
    for p in per_seed:
        r = p["by_attr"]["race"]
        g = p["by_attr"]["gender"]
        e = p["by_attr"]["ethnicity"]
        l = p["by_attr"]["language"]
        print(
            f"Seed {p['seed']:4d} | commit={p['git_commit']} dirty={p['git_dirty']} | "
            f"best_ep={p['best_epoch']} val_auc={p['best_val_auc']*100:.2f}% | "
            f"test_AUC={p['test_summary']['auc_en']*100:.2f}% "
            f"[{p['test_ci_en']['ci_low']*100:.2f}-{p['test_ci_en']['ci_high']*100:.2f}%] | "
            f"race_ES={r['es_auc']*100:.2f}% gender_ES={g['es_auc']*100:.2f}% "
            f"eth_ES={e['es_auc']*100:.2f}% (excl_unk={p['fairclip_excl_unknown']['ethnicity']['es_auc_excl_unknown']*100:.2f}%) "
            f"lang_ES={l['es_auc']*100:.2f}% (excl_unk={p['fairclip_excl_unknown']['language']['es_auc_excl_unknown']*100:.2f}%) | "
            f"missed/1k={p['test_summary']['missed_per_1000_screened_en']:.1f} | "
            f"gpu_hrs={p['gpu_hours']:.4f}"
        )

    print("\n=== 3-SEED MEAN +/- SD (OUR STANDARD EVALUATOR, INCL. UNKNOWN) ===")
    auc_m, auc_sd = mean_sd([p["test_summary"]["auc_en"] for p in per_seed])
    fnr_m, fnr_sd = mean_sd([p["by_attr"]["race"]["fnr"] for p in per_seed])
    miss_m, miss_sd = mean_sd([p["test_summary"]["missed_per_1000_screened_en"] for p in per_seed], scale=1.0)
    tot_gpu = sum(p["gpu_hours"] for p in per_seed)
    print(f"Overall Test AUC : {auc_m:.2f} +/- {auc_sd:.2f}%")
    print(f"Overall FNR      : {fnr_m:.2f} +/- {fnr_sd:.2f}% | Missed/1,000: {miss_m:.1f} +/- {miss_sd:.1f}")
    print(f"Total GPU-hours  : {tot_gpu:.4f} T4 GPU-hrs (mean {tot_gpu/3:.4f}/seed)")

    agg = {"overall": {"auc_mean": auc_m, "auc_sd": auc_sd, "fnr_mean": fnr_m, "fnr_sd": fnr_sd, "missed_mean": miss_m, "missed_sd": miss_sd, "total_gpu_hours": tot_gpu}, "attributes": {}}
    for attr in ("race", "gender", "ethnicity", "language"):
        es_m, es_sd = mean_sd([p["by_attr"][attr]["es_auc"] for p in per_seed])
        es_ex_m, es_ex_sd = mean_sd([p["fairclip_excl_unknown"][attr]["es_auc_excl_unknown"] for p in per_seed])
        dpd_m, dpd_sd = mean_sd([p["by_attr"][attr]["dpd"] for p in per_seed])
        deo_m, deo_sd = mean_sd([p["by_attr"][attr]["deodds"] for p in per_seed])
        dpd05_m, dpd05_sd = mean_sd([p["fairclip_excl_unknown"][attr]["dpd_excl_unknown_t05"] for p in per_seed])
        deo05_m, deo05_sd = mean_sd([p["fairclip_excl_unknown"][attr]["deodds_excl_unknown_t05"] for p in per_seed])
        g_names = sorted(per_seed[0]["by_attr"][attr]["group_auc"].keys())
        g_stats = {}
        for gn in g_names:
            gm, gsd = mean_sd([p["by_attr"][attr]["group_auc"][gn] for p in per_seed])
            g_stats[gn] = (gm, gsd)
        agg["attributes"][attr] = {
            "es_auc": (es_m, es_sd),
            "es_auc_excl_unknown": (es_ex_m, es_ex_sd),
            "dpd": (dpd_m, dpd_sd),
            "deodds": (deo_m, deo_sd),
            "dpd_t05_excl_unk": (dpd05_m, dpd05_sd),
            "deodds_t05_excl_unk": (deo05_m, deo05_sd),
            "groups": g_stats,
        }
        g_str = " · ".join(f"{gn}={gm:.2f}+/-{gsd:.2f}%" for gn, (gm, gsd) in g_stats.items())
        print(
            f"  {attr:9s}: ES-AUC={es_m:.2f}+/-{es_sd:.2f}% "
            f"(excl_unk={es_ex_m:.2f}+/-{es_ex_sd:.2f}%) | "
            f"DPD={dpd_m:.2f}+/-{dpd_sd:.2f}% (t0.5={dpd05_m:.2f}%) | "
            f"DEOdds={deo_m:.2f}+/-{deo_sd:.2f}% (t0.5={deo05_m:.2f}%) | {g_str}"
        )

    # Gate G0 check against R-001 FairCLIP ViT-B/16 (Race)
    pub_fc = PUBLISHED_R001["fairclip_race"]
    pub_clip = PUBLISHED_R001["clip_ft_race"]
    race_es_m = agg["attributes"]["race"]["es_auc"][0]
    delta_auc_fc = auc_m - pub_fc["auc"]
    delta_es_fc = race_es_m - pub_fc["es_auc"]
    delta_auc_clip = auc_m - pub_clip["auc"]
    delta_es_clip = race_es_m - pub_clip["es_auc"]
    g0_pass_fc = (abs(delta_auc_fc) <= 2.0) and (abs(delta_es_fc) <= 2.0)
    print("\n=== GATE G0 COMPARISON ===")
    print(f"vs FairCLIP Table 3 (Race): dAUC = {delta_auc_fc:+.2f} pp (tol +/-2.0), dRace-ES-AUC = {delta_es_fc:+.2f} pp (tol +/-2.0) -> PASS={g0_pass_fc}")
    print(f"vs CLIP-FT  Table 3 (Race): dAUC = {delta_auc_clip:+.2f} pp, dRace-ES-AUC = {delta_es_clip:+.2f} pp")

    # Paired bootstrap gain over off-the-shelf CLIP (R-002) using mean ensemble score & per-seed
    if R002_CSV.exists():
        df0 = pd.read_csv(R002_CSV)
        y0_col = "y" if "y" in df0.columns else "y_true"
        y0 = df0[y0_col].to_numpy(dtype=int)
        s0 = df0["score_en"].to_numpy(dtype=float)
        race0 = df0["race"].astype(str).to_numpy()
        print("\n=== PAIRED BOOTSTRAP vs OFF-THE-SHELF CLIP (R-002) ===")
        for p in per_seed:
            s_i = p["scores_df"]["score_en"].to_numpy(dtype=float)
            d_auc = paired_bootstrap_delta_auc(y0, s_i, s0, n_resamples=1000, seed=42)
            d_es = paired_bootstrap_delta_es_auc(y0, s_i, s0, race0, n_resamples=1000, seed=42)
            dl = delong_paired_test(y0, s_i, s0)
            print(
                f"  Seed {p['seed']:4d} vs R-002: dAUC={d_auc['delta']*100:+.2f} pp "
                f"[95% CI {d_auc['ci_low']*100:+.2f}, {d_auc['ci_high']*100:+.2f}], DeLong z={dl['z_stat']:.2f} p={dl['p_value']:.2e} | "
                f"dRace-ES-AUC={d_es['delta']*100:+.2f} pp "
                f"[95% CI {d_es['ci_low']*100:+.2f}, {d_es['ci_high']*100:+.2f}]"
            )


if __name__ == "__main__":
    main()
