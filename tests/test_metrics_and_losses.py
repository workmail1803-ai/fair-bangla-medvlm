"""Unit tests verifying core thesis equations: ES-AUC (Eq. 2.1), Sinkhorn OT (Eq. 2.3), and Stats (Sec. 5.4)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fair_bangla_vlm.evaluation.metrics import (
    compute_equity_scaled_auc,
    evaluate_paired_multilingual_predictions,
)
from fair_bangla_vlm.evaluation.stats import (
    delong_paired_test,
    holm_bonferroni,
    mcnemar_paired_test,
)
from fair_bangla_vlm.losses.objectives import cross_lingual_consistency_loss
from fair_bangla_vlm.losses.sinkhorn import MultiAttributeSinkhornLoss, pytorch_sinkhorn_1d


def test_es_auc_equals_auc_when_groups_equal() -> None:
    y = np.array([0, 0, 1, 1, 0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.8, 0.9, 0.1, 0.2, 0.8, 0.9])
    g = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])
    es_auc, group_aucs = compute_equity_scaled_auc(y, s, g)
    assert abs(es_auc - 1.0) < 1e-6
    assert group_aucs["A"] == 1.0 and group_aucs["B"] == 1.0


def test_sinkhorn_zero_for_identical_distributions_and_positive_for_shifted() -> None:
    x = torch.tensor([0.1, 0.2, 0.3, 0.4], requires_grad=True)
    d_same = pytorch_sinkhorn_1d(x, x.detach(), blur=0.05)
    d_shift = pytorch_sinkhorn_1d(x, x.detach() + 0.5, blur=0.05)
    assert d_same.item() < 1e-4
    assert d_shift.item() > 0.05
    d_shift.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_multi_attribute_sinkhorn_and_cross_lingual_loss() -> None:
    loss_fn = MultiAttributeSinkhornLoss(prefer_geomloss=False)
    scores = torch.tensor([0.2, 0.3, 0.8, 0.9, 0.1, 0.2, 0.7, 0.8], requires_grad=True)
    attrs = {
        "race": ["Asian", "Asian", "White", "White", "Asian", "Asian", "White", "White"],
        "note_language": ["en", "en", "en", "en", "bn", "bn", "bn", "bn"],
    }
    ot_loss, details = loss_fn(scores, attrs)
    assert ot_loss.item() >= 0.0
    assert "race" in details and "note_language" in details

    e1 = torch.nn.functional.normalize(torch.randn(4, 16), dim=-1)
    assert cross_lingual_consistency_loss(e1, e1).item() < 1e-6


def test_paired_metrics_and_statistical_tests() -> None:
    rng = np.random.default_rng(7)
    y = rng.integers(0, 2, size=80)
    s_en = np.clip(y * 0.6 + rng.normal(0.2, 0.2, size=80), 0, 1)
    s_bn = np.clip(y * 0.4 + rng.normal(0.3, 0.25, size=80), 0, 1)
    attrs = {
        "race": rng.choice(["Asian", "Black", "White"], size=80),
        "gender": rng.choice(["Female", "Male"], size=80),
    }
    rep = evaluate_paired_multilingual_predictions(y, s_en, s_bn, attrs)
    assert "mean_es_auc" in rep["summary"]

    dl = delong_paired_test(y, s_en, s_bn)
    assert 0.0 <= dl["p_value"] <= 1.0

    mc = mcnemar_paired_test(y, (s_en >= 0.5).astype(int), (s_bn >= 0.5).astype(int))
    assert 0.0 <= mc["p_value"] <= 1.0

    adj = holm_bonferroni({"g1": 0.01, "g2": 0.04, "g3": 0.20})
    assert adj["g1"] == 0.03 and adj["g2"] == 0.08 and adj["g3"] == 0.20


if __name__ == "__main__":
    test_es_auc_equals_auc_when_groups_equal()
    test_sinkhorn_zero_for_identical_distributions_and_positive_for_shifted()
    test_multi_attribute_sinkhorn_and_cross_lingual_loss()
    test_paired_metrics_and_statistical_tests()
    print("All thesis unit tests PASSED.")
