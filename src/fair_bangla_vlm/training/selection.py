"""ADR-003 validation model-selection criterion (mean ES-AUC over attributes x languages with AUC floor)."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_SELECTION_ATTRIBUTES = ("race", "gender", "ethnicity", "language")
DEFAULT_SELECTION_LANGUAGES = ("en", "bn")


@dataclass
class SelectionEvaluation:
    metric: str
    criterion_value: float
    val_auc_en: float
    val_auc_bn: float
    val_auc_mean: float
    auc_floor_ref_val: float | None
    auc_floor_margin_pct: float
    auc_floor_threshold: float | None
    constraint_met: bool | None
    components: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_reference_val_auc(ref_run_dir: str | Path) -> float:
    """Read reference validation AUC (mean EN/BN) from a completed plain_lora results.json."""
    res_path = Path(ref_run_dir)
    if res_path.is_dir():
        res_path = res_path / "results.json"
    if not res_path.exists():
        raise FileNotFoundError(f"Reference run results.json not found at {res_path}")
    payload = json.loads(res_path.read_text(encoding="utf-8"))
    sel = payload.get("selection_rule", {})
    if "best_val_auc_mean" in sel and sel["best_val_auc_mean"] is not None:
        return float(sel["best_val_auc_mean"])
    # Fallback to best epoch's validation summary
    best_ep = int(payload.get("best_epoch", 1))
    history = payload.get("history", [])
    for rec in history:
        if int(rec.get("epoch", -1)) == best_ep:
            vs = rec.get("val_summary", {})
            vals = [v for v in (vs.get("auc_en"), vs.get("auc_bn")) if v is not None and math.isfinite(float(v))]
            if vals:
                return float(np.mean(vals))
    raise ValueError(f"Could not extract reference validation AUC from {res_path}")


def compute_adr003_selection(
    val_report: dict[str, Any],
    attributes: tuple[str, ...] | list[str] = DEFAULT_SELECTION_ATTRIBUTES,
    languages: tuple[str, ...] | list[str] = DEFAULT_SELECTION_LANGUAGES,
    auc_floor_ref_val: float | None = None,
    auc_floor_margin_pct: float = 1.0,
) -> SelectionEvaluation:
    """Compute ADR-003 selection score: mean ES-AUC over {race, gender, ethnicity, language} x {EN, BN}.

    Explicitly excludes `note_language` ES-AUC and checks `val_auc_mean >= ref - margin_pct/100`.
    """
    lang_key_map = {
        "en": "english_by_attribute",
        "bn": "bangla_by_attribute",
    }
    components: dict[str, float] = {}
    finite_vals: list[float] = []

    for lang in languages:
        block = val_report.get(lang_key_map.get(lang, f"{lang}_by_attribute"), {})
        if not block and "conditions" in val_report:
            block = val_report["conditions"].get(lang, {}).get("by_attribute", {})
        for attr in attributes:
            if attr == "note_language":
                continue
            attr_metrics = block.get(attr)
            if attr_metrics is None:
                continue
            es = float(attr_metrics.get("es_auc", float("nan")))
            components[f"{lang}_{attr}_es_auc"] = round(es, 4) if math.isfinite(es) else float("nan")
            if math.isfinite(es):
                finite_vals.append(es)

    criterion_val = float(np.mean(finite_vals)) if finite_vals else float("nan")
    summary = val_report.get("summary", {})
    val_auc_en = float(summary.get("auc_en", float("nan")))
    val_auc_bn = float(summary.get("auc_bn", float("nan")))
    auc_parts = [v for v in (val_auc_en, val_auc_bn) if math.isfinite(v)]
    val_auc_mean = float(np.mean(auc_parts)) if auc_parts else float("nan")

    threshold: float | None = None
    constraint_met: bool | None = None
    if auc_floor_ref_val is not None:
        # Support ref on [0, 1] scale (standard in our codebase); margin_pct is in percentage points (1.0 -> 0.01)
        margin = float(auc_floor_margin_pct) / 100.0
        threshold = float(auc_floor_ref_val) - margin
        constraint_met = bool(math.isfinite(val_auc_mean) and val_auc_mean >= threshold - 1e-12)

    return SelectionEvaluation(
        metric="mean_es_auc_attr_x_lang",
        criterion_value=round(criterion_val, 4) if math.isfinite(criterion_val) else float("nan"),
        val_auc_en=round(val_auc_en, 4) if math.isfinite(val_auc_en) else float("nan"),
        val_auc_bn=round(val_auc_bn, 4) if math.isfinite(val_auc_bn) else float("nan"),
        val_auc_mean=round(val_auc_mean, 4) if math.isfinite(val_auc_mean) else float("nan"),
        auc_floor_ref_val=round(float(auc_floor_ref_val), 4) if auc_floor_ref_val is not None else None,
        auc_floor_margin_pct=float(auc_floor_margin_pct),
        auc_floor_threshold=round(threshold, 4) if threshold is not None else None,
        constraint_met=constraint_met,
        components=components,
    )


class ADR003CheckpointSelector:
    """Tracks the best validation checkpoint under ADR-003 constrained ES-AUC maximization."""

    def __init__(
        self,
        attributes: tuple[str, ...] | list[str] = DEFAULT_SELECTION_ATTRIBUTES,
        languages: tuple[str, ...] | list[str] = DEFAULT_SELECTION_LANGUAGES,
        auc_floor_reference: str = "plain_lora",
        auc_floor_ref_val: float | None = None,
        auc_floor_margin_pct: float = 1.0,
    ) -> None:
        self.attributes = tuple(attributes)
        self.languages = tuple(languages)
        self.auc_floor_reference = auc_floor_reference
        self.auc_floor_ref_val = auc_floor_ref_val
        self.auc_floor_margin_pct = float(auc_floor_margin_pct)

        self.best_epoch: int = 0
        self.best_eval: SelectionEvaluation | None = None
        self.has_feasible: bool = False

    def evaluate_epoch(self, epoch: int, val_report: dict[str, Any]) -> tuple[SelectionEvaluation, bool]:
        """Score an epoch and return (SelectionEvaluation, is_new_best)."""
        ev = compute_adr003_selection(
            val_report,
            attributes=self.attributes,
            languages=self.languages,
            auc_floor_ref_val=self.auc_floor_ref_val,
            auc_floor_margin_pct=self.auc_floor_margin_pct,
        )
        score = ev.criterion_value if math.isfinite(ev.criterion_value) else -float("inf")
        feasible = ev.constraint_met is not False  # True or None (unconstrained)

        is_new_best = False
        if self.best_eval is None:
            is_new_best = True
        else:
            prev_score = self.best_eval.criterion_value if math.isfinite(self.best_eval.criterion_value) else -float("inf")
            if feasible and not self.has_feasible:
                # Any feasible epoch strictly beats any prior infeasible epoch
                is_new_best = True
            elif feasible == self.has_feasible and score > prev_score:
                is_new_best = True

        if is_new_best:
            self.best_epoch = epoch
            self.best_eval = ev
            if feasible:
                self.has_feasible = True

        return ev, is_new_best

    def summary_dict(self) -> dict[str, Any]:
        return {
            "metric": "mean_es_auc_attr_x_lang",
            "attributes": list(self.attributes),
            "languages": list(self.languages),
            "auc_floor_reference": self.auc_floor_reference,
            "auc_floor_ref_val": self.auc_floor_ref_val,
            "auc_floor_margin_pct": self.auc_floor_margin_pct,
            "best_epoch": self.best_epoch,
            "best_val_criterion": self.best_eval.criterion_value if self.best_eval else None,
            "best_val_auc_mean": self.best_eval.val_auc_mean if self.best_eval else None,
            "constraint_met": self.best_eval.constraint_met if self.best_eval else None,
        }
