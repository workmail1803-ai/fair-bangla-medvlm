"""Unit tests for P1-T07: method-vs-method statistics, Holm family correction, seed aggregation, test_scores.csv."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from fair_bangla_vlm.evaluation.stats import (
    aggregate_seeds,
    compare_methods_against_baselines,
    paired_bootstrap_delta_auc,
    paired_bootstrap_delta_es_auc,
    save_test_scores_csv,
)


def test_paired_bootstrap_and_method_family_detect_known_improvement() -> None:
    rng = np.random.default_rng(42)
    n = 300
    y = rng.integers(0, 2, size=n)
    groups = rng.choice(["asian", "black", "white"], size=n, p=[0.2, 0.3, 0.5])

    # Strong fair model (high AUC across all groups)
    s_proposed = np.clip(0.2 + 0.65 * y + rng.normal(0, 0.18, size=n), 0.0, 1.0)
    # Weak biased baseline (worse overall + extra noise on minority group)
    noise_base = np.where(groups == "asian", 0.55, 0.25)
    s_weak = np.clip(0.3 + 0.35 * y + rng.normal(0, noise_base), 0.0, 1.0)
    # Near-identical baseline
    s_tie = np.clip(s_proposed + rng.normal(0, 0.02, size=n), 0.0, 1.0)

    d_auc = paired_bootstrap_delta_auc(y, s_proposed, s_weak, n_resamples=120, seed=42)
    assert d_auc["delta"] > 0.05
    assert d_auc["ci_low"] > 0.0
    assert d_auc["p_value"] < 0.05

    d_es = paired_bootstrap_delta_es_auc(y, s_proposed, s_weak, groups, n_resamples=120, seed=42)
    assert d_es["delta"] > 0.05
    assert d_es["ci_low"] > 0.0
    assert d_es["p_value"] < 0.05

    fam = compare_methods_against_baselines(
        y,
        {"proposed": s_proposed, "weak_base": s_weak, "tie_base": s_tie},
        groups,
        reference_method="proposed",
        n_resamples=120,
        seed=42,
    )
    assert fam["comparisons"]["weak_base"]["delong_auc"]["p_holm"] < 0.05
    assert fam["comparisons"]["weak_base"]["bootstrap_delta_es_auc"]["p_holm"] < 0.05
    assert fam["comparisons"]["tie_base"]["delong_auc"]["p_holm"] > 0.05


def test_aggregate_seeds_and_save_test_scores_csv(tmp_path: Path) -> None:
    agg = aggregate_seeds([{"auc": 0.70, "es_auc": 0.62}, {"auc": 0.72, "es_auc": 0.64}, {"auc": 0.74, "es_auc": 0.66}])
    assert agg["auc"]["mean"] == 0.72
    assert abs(agg["auc"]["sd"] - 0.02) < 1e-4
    assert agg["auc"]["n_seeds"] == 3

    out = save_test_scores_csv(
        tmp_path / "test_scores.csv",
        patient_ids=["p1", "p2", "p3"],
        y_true=np.array([0, 1, 1]),
        score_columns={"score_en": np.array([0.2, 0.8, 0.7]), "score_bn": np.array([0.3, 0.6, 0.75])},
        attributes={"race": np.array(["white", "black", "asian"])},
    )
    df = pd.read_csv(out)
    assert list(df.columns) == ["patient_id", "y", "race", "score_en", "score_bn"]
    assert len(df) == 3
