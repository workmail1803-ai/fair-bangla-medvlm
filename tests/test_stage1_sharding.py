"""Unit tests for Stage 1 dual-GPU sharding & shard merger (P3-T03)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest


def _make_shard_df(start_id: int, n: int) -> pd.DataFrame:
    rows = []
    for i in range(start_id, start_id + n):
        split = "training" if i % 10 < 7 else ("validation" if i % 10 == 7 else "test")
        rows.append(
            {
                "patient_id": f"p_{i:05d}",
                "filename": f"data_{i:05d}.npz",
                "split": split,
                "glaucoma": i % 2,
                "race": ["asian", "black", "white"][i % 3],
                "gender": ["female", "male"][i % 2],
                "ethnicity": "non-hispanic",
                "language": "english",
                "note_en": f"IOP is {14 + (i % 10)} mmHg OD without glaucoma.",
                "note_bn": f"ডান চোখে চোখের চাপ {14 + (i % 10)} mmHg, গ্লুকোমা নেই।",
                "note_bn_cm": f"OD-তে IOP {14 + (i % 10)} mmHg, glaucoma নেই।",
                "note_bt_en": f"Right eye IOP is {14 + (i % 10)} mmHg, no glaucoma.",
                "translation_selected_system": "nllb" if i % 2 == 0 else "banglat5",
                "qc_bt_chrf_pp": 62.5,
                "qc_labse_cosine": 0.88,
                "back_translation_f1": 0.72,
                "glossary_adherence_score": 0.85,
                "qc_number_preserved": True,
                "qc_negation_mismatch": False,
                "qc_laterality_mismatch": False,
                "back_translation_flag": False,
            }
        )
    return pd.DataFrame(rows)


def test_merge_stage1_shards_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify merge_stage1_shards concatenates shards, writes QC/results/meta, and cleans shard CSVs."""
    run_dir = tmp_path / "full_test"
    run_dir.mkdir(parents=True, exist_ok=True)
    _make_shard_df(0, 6).to_csv(run_dir / "shard_0_of_2.csv", index=False, encoding="utf-8")
    _make_shard_df(6, 4).to_csv(run_dir / "shard_1_of_2.csv", index=False, encoding="utf-8")
    (run_dir / "shard_0_of_2.json").write_text(json.dumps({"elapsed_seconds": 100.0, "gpu_hours": 0.0278}), encoding="utf-8")
    (run_dir / "shard_1_of_2.json").write_text(json.dumps({"elapsed_seconds": 95.0, "gpu_hours": 0.0264}), encoding="utf-8")

    # Monkeypatch heavy tokenizer / plotting inside a lightweight in-process import test
    repo_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo_root / "scripts"))
    sys.path.insert(0, str(repo_root / "src"))
    import merge_stage1_shards as merger

    monkeypatch.setattr(
        merger,
        "analyze_token_lengths",
        lambda df, clip_limit=77: {
            "clip_limit": clip_limit,
            "tokenizers": {
                "clip_bpe": {
                    "label": "CLIP-BPE",
                    "token_limit": 77,
                    "en_mean_tokens": 35.0,
                    "bn_mean_tokens": 210.0,
                    "bn_to_en_ratio": 6.0,
                    "bn_pct_truncated": 100.0,
                    "bn_mean_pct_retained": 40.0,
                }
            },
        },
    )
    monkeypatch.setattr(merger, "plot_tokenization_tax", lambda rep, path: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "merge_stage1_shards.py",
            "--config",
            str(repo_root / "configs" / "stage1_translation.yaml"),
            "--run-dir",
            str(run_dir),
            "--num-shards",
            "2",
            "--expected-rows",
            "10",
        ],
    )
    merger.main()

    merged_csv = run_dir / "fairvlmed_paired_en_bn.csv"
    assert merged_csv.exists()
    df_out = pd.read_csv(merged_csv)
    assert len(df_out) == 10
    assert df_out["patient_id"].nunique() == 10
    assert (run_dir / "human_review_sample.csv").exists()
    assert (run_dir / "bn_cm_examples.md").exists()
    assert (run_dir / "results.json").exists()
    assert (run_dir / "run_meta.json").exists()
    # Shard CSVs cleaned up by default
    assert not (run_dir / "shard_0_of_2.csv").exists()
    assert not (run_dir / "shard_1_of_2.csv").exists()
    res = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    assert res["n_translated"] == 10
    assert res["total_gpu_hours"] == pytest.approx(0.0542, abs=1e-4)
    assert res["wall_seconds_max_shard"] == 100.0


def test_merge_stage1_shards_rejects_empty_bn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Merger must fail loudly if any note_bn is empty (no silent fallback)."""
    run_dir = tmp_path / "bad_run"
    run_dir.mkdir(parents=True, exist_ok=True)
    df0 = _make_shard_df(0, 3)
    df0.loc[1, "note_bn"] = ""
    df0.to_csv(run_dir / "shard_0_of_2.csv", index=False, encoding="utf-8")
    _make_shard_df(3, 2).to_csv(run_dir / "shard_1_of_2.csv", index=False, encoding="utf-8")

    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "scripts" / "merge_stage1_shards.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--config",
            str(repo_root / "configs" / "stage1_translation.yaml"),
            "--run-dir",
            str(run_dir),
            "--num-shards",
            "2",
            "--expected-rows",
            "5",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "empty note_bn" in proc.stderr
