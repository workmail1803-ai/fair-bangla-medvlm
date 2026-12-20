"""Unit tests for P1-T09: run_meta.json provenance and outputs/_smoke/ separation."""

from __future__ import annotations

import json
from pathlib import Path

from fair_bangla_vlm.utils.provenance import resolve_run_dir, write_run_meta


def test_resolve_run_dir_separates_smoke_outputs(tmp_path: Path) -> None:
    real_dir = resolve_run_dir(tmp_path / "outputs" / "stage3", "stage3", "proposed_seed42", smoke_test=False)
    smoke_dir = resolve_run_dir(tmp_path / "outputs" / "stage3", "stage3", "proposed_seed42", smoke_test=True)

    assert "_smoke" not in real_dir.as_posix()
    assert real_dir.as_posix().endswith("outputs/stage3/proposed_seed42")
    assert smoke_dir.as_posix().endswith("outputs/_smoke/stage3/proposed_seed42")


def test_write_run_meta_records_required_provenance_fields(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("patient_id,note_en\np1,hello\n", encoding="utf-8")
    run_dir = tmp_path / "outputs" / "stage3" / "run1"

    meta_path = write_run_meta(
        run_dir=run_dir,
        stage="stage3",
        resolved_config={"stage3": {"method": "proposed"}},
        seed=42,
        argv=["run_stage3_train.py", "--seed", "42"],
        smoke_test=False,
        manifest_path=manifest,
    )
    assert meta_path.exists()
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    for key in ("stage", "is_smoke_test", "timestamp_utc", "seed", "argv", "gpu", "libraries", "resolved_config", "manifest_sha256", "git_commit"):
        assert key in data
    assert data["seed"] == 42
    assert data["libraries"]["torch"] is not None
    assert data["manifest_sha256"] is not None and len(data["manifest_sha256"]) == 64
