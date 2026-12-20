"""Unit tests for P1-T17: ADR-003 validation model-selection criterion and AUC floor constraint."""

from __future__ import annotations

import json
from pathlib import Path

from fair_bangla_vlm.training.selection import (
    ADR003CheckpointSelector,
    compute_adr003_selection,
    load_reference_val_auc,
)


def _mock_val_report(
    en_es: dict[str, float],
    bn_es: dict[str, float],
    auc_en: float,
    auc_bn: float,
    note_lang_es: float = 0.10,
) -> dict:
    return {
        "summary": {"auc_en": auc_en, "auc_bn": auc_bn},
        "note_language": {"es_auc": note_lang_es},
        "english_by_attribute": {k: {"es_auc": v} for k, v in en_es.items()},
        "bangla_by_attribute": {k: {"es_auc": v} for k, v in bn_es.items()},
    }


def test_adr003_excludes_note_language_and_averages_4_attrs_x_2_langs() -> None:
    en_es = {"race": 0.70, "gender": 0.72, "ethnicity": 0.68, "language": 0.66}
    bn_es = {"race": 0.60, "gender": 0.62, "ethnicity": 0.58, "language": 0.56}
    rep_a = _mock_val_report(en_es, bn_es, auc_en=0.75, auc_bn=0.65, note_lang_es=0.01)
    rep_b = _mock_val_report(en_es, bn_es, auc_en=0.75, auc_bn=0.65, note_lang_es=0.99)

    ev_a = compute_adr003_selection(rep_a, auc_floor_ref_val=0.705, auc_floor_margin_pct=1.0)
    ev_b = compute_adr003_selection(rep_b, auc_floor_ref_val=0.705, auc_floor_margin_pct=1.0)

    expected_mean = (0.70 + 0.72 + 0.68 + 0.66 + 0.60 + 0.62 + 0.58 + 0.56) / 8.0
    assert abs(ev_a.criterion_value - expected_mean) < 1e-4
    assert ev_a.criterion_value == ev_b.criterion_value
    assert len(ev_a.components) == 8
    # val_auc_mean = 0.70 >= 0.705 - 0.01 = 0.695
    assert ev_a.constraint_met is True


def test_selector_prefers_feasible_epoch_over_higher_infeasible_es_auc() -> None:
    selector = ADR003CheckpointSelector(auc_floor_ref_val=0.75, auc_floor_margin_pct=1.0)
    # Epoch 1: very high ES-AUC (0.80) but AUC collapses to 0.70 (< 0.74 floor) -> infeasible
    ep1 = _mock_val_report(
        {"race": 0.80, "gender": 0.80, "ethnicity": 0.80, "language": 0.80},
        {"race": 0.80, "gender": 0.80, "ethnicity": 0.80, "language": 0.80},
        auc_en=0.70,
        auc_bn=0.70,
    )
    # Epoch 2: lower ES-AUC (0.68) but meets floor (0.745 >= 0.74) -> feasible!
    ep2 = _mock_val_report(
        {"race": 0.68, "gender": 0.68, "ethnicity": 0.68, "language": 0.68},
        {"race": 0.68, "gender": 0.68, "ethnicity": 0.68, "language": 0.68},
        auc_en=0.75,
        auc_bn=0.74,
    )
    # Epoch 3: feasible and higher ES-AUC (0.71) -> new best!
    ep3 = _mock_val_report(
        {"race": 0.71, "gender": 0.71, "ethnicity": 0.71, "language": 0.71},
        {"race": 0.71, "gender": 0.71, "ethnicity": 0.71, "language": 0.71},
        auc_en=0.76,
        auc_bn=0.74,
    )

    ev1, best1 = selector.evaluate_epoch(1, ep1)
    assert ev1.constraint_met is False and best1 is True
    ev2, best2 = selector.evaluate_epoch(2, ep2)
    assert ev2.constraint_met is True and best2 is True
    ev3, best3 = selector.evaluate_epoch(3, ep3)
    assert ev3.constraint_met is True and best3 is True
    assert selector.best_epoch == 3
    assert selector.summary_dict()["constraint_met"] is True


def test_load_reference_val_auc(tmp_path: Path) -> None:
    res = tmp_path / "results.json"
    res.write_text(json.dumps({"selection_rule": {"best_val_auc_mean": 0.7123}}), encoding="utf-8")
    assert abs(load_reference_val_auc(tmp_path) - 0.7123) < 1e-6
