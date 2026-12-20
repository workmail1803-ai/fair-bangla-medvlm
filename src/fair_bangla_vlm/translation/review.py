"""Stratified human translation review sheet generator and Cohen's kappa scorer (Appendix B.2)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score


def build_human_review_sheet(
    df: pd.DataFrame,
    sample_size: int = 200,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a de-identified review CSV containing flagged notes + stratified demographic sample."""
    rng = np.random.default_rng(seed)
    flagged = df[df.get("back_translation_flag", False) == True].copy()  # noqa: E712

    remaining_budget = max(0, sample_size - len(flagged))
    unflagged = df[~df.index.isin(flagged.index)].copy()

    sampled_parts = [flagged]
    if remaining_budget > 0 and len(unflagged) > 0:
        strata_cols = [c for c in ("race", "gender", "glaucoma") if c in unflagged.columns]
        if strata_cols:
            unflagged["_stratum"] = unflagged[strata_cols].astype(str).agg("|".join, axis=1)
            groups = list(unflagged.groupby("_stratum"))
            per_group = max(1, remaining_budget // max(1, len(groups)))
            picked = []
            for _, g in groups:
                take = min(len(g), per_group)
                idx = rng.choice(g.index.to_numpy(), size=take, replace=False)
                picked.append(unflagged.loc[idx])
            strat_df = pd.concat(picked, ignore_index=False).drop(columns=["_stratum"])
            if len(strat_df) > remaining_budget:
                strat_df = strat_df.sample(n=remaining_budget, random_state=seed)
            sampled_parts.append(strat_df)
        else:
            take = min(len(unflagged), remaining_budget)
            sampled_parts.append(unflagged.sample(n=take, random_state=seed))

    review = pd.concat(sampled_parts, ignore_index=True).drop_duplicates(subset=["patient_id"])

    # Keep only de-identified fields + Appendix B.2 rating columns (no model predictions!)
    keep_cols = [
        c
        for c in (
            "patient_id",
            "split",
            "race",
            "gender",
            "glaucoma",
            "note_en",
            "note_bn",
            "back_translation_en",
            "back_translation_f1",
            "back_translation_flag",
        )
        if c in review.columns
    ]
    out = review[keep_cols].copy()
    out["adequacy_1_5"] = ""
    out["fluency_1_5"] = ""
    out["clinical_terms_correct"] = ""
    out["critical_error_yn"] = ""
    out["corrected_note_bn"] = ""
    out["reviewer_notes"] = ""
    return out


def compute_review_agreement(
    reviewer_a_csv: str | Path,
    reviewer_b_csv: str | Path,
) -> dict[str, Any]:
    """Compute Cohen's kappa across two independent reviewers (Appendix B.2 rule 4)."""
    df_a = pd.read_csv(reviewer_a_csv)
    df_b = pd.read_csv(reviewer_b_csv)
    merged = df_a.merge(df_b, on="patient_id", suffixes=("_a", "_b"))

    results: dict[str, Any] = {"shared_samples": len(merged)}
    for col, weights in [
        ("adequacy_1_5", "quadratic"),
        ("fluency_1_5", "quadratic"),
        ("clinical_terms_correct", None),
        ("critical_error_yn", None),
    ]:
        ca, cb = f"{col}_a", f"{col}_b"
        if ca in merged.columns and cb in merged.columns:
            valid = merged[[ca, cb]].dropna()
            if len(valid) >= 2:
                kappa = cohen_kappa_score(valid[ca], valid[cb], weights=weights)
                results[f"kappa_{col}"] = round(float(kappa), 4)
    return results
