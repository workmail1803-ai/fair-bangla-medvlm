"""Unit tests for P1-T03: guard against silent BN->EN fallback and validate BN-CM / BT-EN columns."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fair_bangla_vlm.data.fairvlmed import PairedFairVLMedDataset


def _make_tiny_dataset(tmp_path: Path, df: pd.DataFrame) -> Path:
    img_dir = tmp_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for fn in df["filename"]:
        p = tmp_path / fn
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, slo_fundus=np.zeros((32, 32), dtype=np.uint8))
    return tmp_path


def test_raises_value_error_with_missing_bn_count_by_default(tmp_path: Path) -> None:
    df = pd.DataFrame(
        [
            {"patient_id": "p1", "filename": "images/p1.npz", "split": "test", "glaucoma": 1, "note_en": "glaucoma", "note_bn": "গ্লুকোমা", "race": "Asian", "gender": "Female", "ethnicity": "Non-Hispanic", "language": "English"},
            {"patient_id": "p2", "filename": "images/p2.npz", "split": "test", "glaucoma": 0, "note_en": "normal", "note_bn": "", "race": "White", "gender": "Male", "ethnicity": "Non-Hispanic", "language": "English"},
            {"patient_id": "p3", "filename": "images/p3.npz", "split": "test", "glaucoma": 1, "note_en": "suspect", "note_bn": "   ", "race": "Black", "gender": "Female", "ethnicity": "Non-Hispanic", "language": "English"},
        ]
    )
    root = _make_tiny_dataset(tmp_path, df)

    with pytest.raises(ValueError, match=r"2/3 missing or empty notes in required column 'note_bn'"):
        PairedFairVLMedDataset(df, root, split="test")

    # Explicit smoke fallback works only when opted in
    ds_fb = PairedFairVLMedDataset(df, root, split="test", allow_en_fallback=True)
    assert ds_fb[1]["note_bn"] == "normal"


def test_validates_bn_cm_and_bt_en_when_requested(tmp_path: Path) -> None:
    df = pd.DataFrame(
        [
            {
                "patient_id": "p1", "filename": "images/p1.npz", "split": "test", "glaucoma": 1,
                "note_en": "glaucoma", "note_bn": "গ্লুকোমা", "note_bn_cm": "glaucoma রোগী", "note_bt_en": "glaucoma",
                "race": "Asian", "gender": "Female", "ethnicity": "Non-Hispanic", "language": "English",
            },
            {
                "patient_id": "p2", "filename": "images/p2.npz", "split": "test", "glaucoma": 0,
                "note_en": "normal", "note_bn": "স্বাভাবিক", "note_bn_cm": "", "note_bt_en": "normal",
                "race": "White", "gender": "Male", "ethnicity": "Non-Hispanic", "language": "English",
            },
        ]
    )
    root = _make_tiny_dataset(tmp_path, df)

    # Passes when only note_en & note_bn are required
    ds_ok = PairedFairVLMedDataset(df, root, split="test", required_note_cols=("note_en", "note_bn"))
    assert ds_ok[0]["note_bn_cm"] == "glaucoma রোগী"
    assert ds_ok[0]["note_bt_en"] == "glaucoma"

    # Raises when note_bn_cm is requested and has missing rows
    with pytest.raises(ValueError, match=r"1/2 missing or empty notes in required column 'note_bn_cm'"):
        PairedFairVLMedDataset(df, root, split="test", required_note_cols=("note_en", "note_bn", "note_bn_cm"))

    # Raises when missing column altogether
    df_no_bt = df.drop(columns=["note_bt_en"])
    with pytest.raises(ValueError, match=r"Required text column 'note_bt_en' is missing"):
        PairedFairVLMedDataset(df_no_bt, root, split="test", required_note_cols=("note_en", "note_bt_en"))
