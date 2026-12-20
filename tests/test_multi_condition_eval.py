"""Unit tests for P1-T11: multi-condition N-way evaluation, CLFR, missed-per-1000, and low-n flags."""

from __future__ import annotations

import numpy as np

from fair_bangla_vlm.evaluation.metrics import (
    compute_clfr,
    compute_missed_per_1000,
    evaluate_multi_condition_predictions,
)


def test_clfr_and_missed_per_1000_exact_values() -> None:
    # 10 screened patients, 5 true positives (indices 0..4), 5 negatives (indices 5..9)
    y = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0])
    pred_en = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])  # 1 FN out of 10 screened -> 100 per 1000 screened, 200 per 1000 pos
    pred_bn = np.array([1, 1, 0, 0, 0, 1, 0, 0, 0, 0])  # 3 FN out of 10 screened -> 300 per 1000 screened, 600 per 1000 pos

    m_en = compute_missed_per_1000(y, pred_en)
    m_bn = compute_missed_per_1000(y, pred_bn)
    assert m_en["missed_per_1000_screened"] == 100.0
    assert m_en["missed_per_1000_positives"] == 200.0
    assert m_bn["missed_per_1000_screened"] == 300.0
    assert m_bn["missed_per_1000_positives"] == 600.0

    # Flips between pred_en and pred_bn: indices 2, 3 (pos->neg) and 5 (neg->pos) => 3/10 = 0.30
    clfr = compute_clfr(pred_en, pred_bn, y_true=y)
    assert clfr["clfr"] == 0.3
    assert clfr["pos_to_neg_flip_rate"] == 0.2
    assert clfr["neg_to_pos_flip_rate"] == 0.1
    # 2 out of 5 true positives detected in EN flipped to FN in BN => 0.40
    assert clfr["harmful_fn_flip_rate"] == 0.4


def test_multi_condition_n_way_evaluation_and_low_n_flag() -> None:
    rng = np.random.default_rng(7)
    n = 140
    # white: 60 negatives + 60 positives (>= 50 -> low_n False); asian: 10 neg + 10 pos (< 50 -> low_n True)
    y = np.array([0] * 60 + [1] * 60 + [0] * 10 + [1] * 10)
    attrs = {
        "race": np.array(["white"] * 120 + ["asian"] * 20),
        "gender": np.array(["female", "male"] * 70),
    }
    scores = {
        "en": np.clip(0.2 + 0.6 * y + rng.normal(0, 0.15, n), 0, 1),
        "bn": np.clip(0.25 + 0.4 * y + rng.normal(0, 0.20, n), 0, 1),
        "bn_cm": np.clip(0.22 + 0.5 * y + rng.normal(0, 0.17, n), 0, 1),
        "bt_en": np.clip(0.21 + 0.55 * y + rng.normal(0, 0.16, n), 0, 1),
    }
    thresholds = {"en": 0.5, "bn": 0.5, "bn_cm": 0.5, "bt_en": 0.5}

    rep = evaluate_multi_condition_predictions(y, scores, thresholds, attrs, reference_condition="en")
    assert rep["conditions_evaluated"] == ["en", "bn", "bn_cm", "bt_en"]
    assert rep["summary_by_condition"]["en"]["clfr_vs_ref"] == 0.0
    assert rep["summary_by_condition"]["bn"]["clfr_vs_ref"] > 0.0
    # Subgroup CLFR exists for every condition & attribute
    assert "asian" in rep["conditions"]["bn"]["clfr_vs_ref_by_attribute"]["race"]
    # Asian has <= 20 positives (< 50) -> low_n_flags must be True
    assert rep["conditions"]["en"]["by_attribute"]["race"]["low_n_flags"]["asian"] is True
    assert rep["conditions"]["en"]["by_attribute"]["race"]["low_n_flags"]["white"] is False
