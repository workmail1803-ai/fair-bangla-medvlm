"""Run provenance (`run_meta.json`) and smoke-output directory routing (P1-T09)."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch


def resolve_run_dir(
    base_output_dir: str | Path,
    stage: str,
    run_name: str,
    smoke_test: bool = False,
) -> Path:
    """Route smoke tests strictly under `outputs/_smoke/<stage>/<run_name>`."""
    root = Path(base_output_dir)
    if smoke_test:
        # Ensure smoke outputs never mix with real `outputs/stage*` runs
        if root.name == stage:
            root = root.parent
        out = root / "_smoke" / stage / run_name
    else:
        out = (root / run_name) if root.name == stage else (root / stage / run_name)
    out.mkdir(parents=True, exist_ok=True)
    return out


def compute_file_sha256(path: str | Path | None) -> str | None:
    if path is None:
        return None
    p = Path(path)
    if not p.exists() or not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _git_info(cwd: Path | None = None) -> dict[str, Any]:
    repo_root = cwd or Path(__file__).resolve().parents[3]
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=10,
        )
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if commit.returncode == 0:
            return {
                "git_commit": commit.stdout.strip(),
                "git_commit_short": commit.stdout.strip()[:7],
                "git_dirty": bool(status.stdout.strip()),
            }
    except Exception:  # noqa: BLE001
        pass
    # Fallback for remote Colab bundles where `.git/` is omitted (injected by colab_launch.ps1)
    for cand in (repo_root / ".git_provenance.json", Path.cwd() / ".git_provenance.json"):
        if cand.exists():
            try:
                data = json.loads(cand.read_text(encoding="utf-8-sig"))
                return {
                    "git_commit": data.get("git_commit"),
                    "git_commit_short": data.get("git_commit_short"),
                    "git_dirty": data.get("git_dirty"),
                }
            except Exception:  # noqa: BLE001
                pass
    return {"git_commit": None, "git_commit_short": None, "git_dirty": None}


def _library_versions() -> dict[str, str | None]:
    pkgs = (
        "torch",
        "torchvision",
        "transformers",
        "peft",
        "open-clip-torch",
        "geomloss",
        "scikit-learn",
        "fairlearn",
        "scipy",
        "pandas",
        "numpy",
    )
    out: dict[str, str | None] = {"python": platform.python_version()}
    for pkg in pkgs:
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def _gpu_info() -> dict[str, Any]:
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        return {
            "cuda_available": True,
            "device_name": props.name,
            "total_vram_gb": round(props.total_memory / (1024**3), 2),
            "cuda_version": torch.version.cuda,
        }
    return {
        "cuda_available": False,
        "device_name": "CPU",
        "total_vram_gb": 0.0,
        "cuda_version": torch.version.cuda,
    }


def write_run_meta(
    run_dir: str | Path,
    stage: str,
    resolved_config: dict[str, Any],
    seed: int,
    argv: list[str] | None = None,
    smoke_test: bool = False,
    manifest_path: str | Path | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write mandatory `run_meta.json` provenance file into a run directory."""
    out_dir = Path(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {
        "schema_version": "1.0",
        "stage": stage,
        "is_smoke_test": bool(smoke_test),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": int(seed),
        "argv": list(argv) if argv is not None else list(sys.argv),
        "platform": platform.platform(),
        "gpu": _gpu_info(),
        "libraries": _library_versions(),
        "manifest_path": str(manifest_path) if manifest_path is not None else None,
        "manifest_sha256": compute_file_sha256(manifest_path),
        "resolved_config": resolved_config,
        **_git_info(),
    }
    if extra:
        meta["extra"] = extra

    meta_path = out_dir / "run_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return meta_path
