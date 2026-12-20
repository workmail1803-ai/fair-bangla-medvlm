"""Prompt ensemble loader for meaning-equivalent EN/BN/BN-CM evaluation (P1-T02)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_prompts(
    prompts_cfg: dict[str, Any] | None = None,
    prompts_file: str | Path | None = None,
    conditions: tuple[str, ...] | list[str] | None = None,
) -> dict[str, dict[str, list[str]]]:
    """Load prompt templates from `configs/prompts.yaml` (preferred) or inline config fallback.

    Returns normalized `{cond: {"negative": [...], "positive": [...]}}` so ensemble averaging
    works identically for single prompts and multi-template ensembles.
    """
    raw: dict[str, Any]
    if prompts_file is not None and Path(prompts_file).exists():
        with Path(prompts_file).open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
    elif prompts_cfg is not None:
        raw = prompts_cfg
    else:
        raise ValueError("Provide either prompts_file or prompts_cfg.")

    keys = list(conditions) if conditions is not None else list(raw.keys())
    normalized: dict[str, dict[str, list[str]]] = {}
    for cond in keys:
        if cond not in raw:
            raise KeyError(f"Prompt condition '{cond}' not found in prompts configuration.")
        entry = raw[cond]
        neg = [entry["negative"]] if isinstance(entry["negative"], str) else list(entry["negative"])
        pos = [entry["positive"]] if isinstance(entry["positive"], str) else list(entry["positive"])
        if not neg or not pos:
            raise ValueError(f"Prompt condition '{cond}' must have non-empty negative and positive templates.")
        normalized[cond] = {"negative": neg, "positive": pos}
    return normalized
