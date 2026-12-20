"""Unit tests for P1-T05: GroupStratifiedBatchSampler and OT active-group diagnostic logging."""

from __future__ import annotations

from collections import Counter

import pytest
import torch

from fair_bangla_vlm.data.samplers import GroupStratifiedBatchSampler
from fair_bangla_vlm.losses.sinkhorn import MultiAttributeSinkhornLoss


def test_stratified_sampler_meets_min_per_group_every_batch() -> None:
    # Mimic Harvard-FairVLMed race skew: 8% Asian, 15% Black, 77% White
    labels = ["asian"] * 8 + ["black"] * 15 + ["white"] * 77
    sampler = GroupStratifiedBatchSampler(labels, batch_size=32, min_per_group=4, seed=42)

    batches = list(sampler)
    assert len(batches) == len(sampler)
    for b in batches:
        assert len(b) == 32
        counts = Counter(labels[i] for i in b)
        assert counts["asian"] >= 4
        assert counts["black"] >= 4
        assert counts["white"] >= 4


def test_stratified_sampler_rejects_infeasible_min_per_group() -> None:
    labels = ["asian", "black", "white"] * 10
    with pytest.raises(ValueError, match="Cannot guarantee min_per_group"):
        GroupStratifiedBatchSampler(labels, batch_size=8, min_per_group=4)


def test_sinkhorn_logs_active_groups_per_batch() -> None:
    loss_fn = MultiAttributeSinkhornLoss(min_group_size=2, prefer_geomloss=False)
    scores = torch.linspace(10.0, 25.0, steps=12, requires_grad=True)
    attrs = {
        "race": ["asian"] * 4 + ["black"] * 4 + ["white"] * 4,
        "gender": ["female"] * 6 + ["male"] * 6,
    }
    ot, details = loss_fn(scores, attrs)
    assert ot.item() >= 0.0
    assert details["active_groups_race"] == 3.0
    assert details["active_groups_gender"] == 2.0
    assert details["active_groups_total"] == 5.0
