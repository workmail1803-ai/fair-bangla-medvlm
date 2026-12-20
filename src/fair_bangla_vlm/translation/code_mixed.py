"""Stage 1 Code-Mixed Bangla (BN-CM) generator reflecting real Bangladeshi clinical notes (P1-T10, ADR-008)."""

from __future__ import annotations

from typing import Any

import pandas as pd


def build_code_mixed_note(
    bn_text: str,
    glossary: list[dict[str, Any]],
) -> str:
    """Restore Bangla ophthalmology glossary terms to English using collision-free longest-match sentinels.

    Terms with `keep_in_en_for_cm: false` (e.g., everyday non-technical words like 'ডান চোখ') remain in Bangla,
    while clinical/diagnostic terms (e.g., 'গ্লুকোমা', 'কাপ-টু-ডিস্ক অনুপাত', 'ইন্ট্রাঅকুলার চাপ') are restored
    to English, mirroring how Bangladeshi ophthalmologists write mixed Bangla-English clinical notes.
    """
    eligible = [
        (str(entry["bn"]).strip(), str(entry["en"]).strip())
        for entry in glossary
        if entry.get("keep_in_en_for_cm", True)
        and str(entry.get("bn", "")).strip()
        and str(entry.get("en", "")).strip()
    ]
    # Sort longest Bangla term first so multi-word clinical phrases match before single-word sub-terms
    eligible.sort(key=lambda pair: len(pair[0]), reverse=True)

    text = str(bn_text)
    sentinels: list[tuple[str, str]] = []
    for idx, (bn_term, en_term) in enumerate(eligible):
        if bn_term in text:
            token = f"__CMTERM_{idx}__"
            text = text.replace(bn_term, token)
            sentinels.append((token, en_term))

    for token, en_term in sentinels:
        text = text.replace(token, en_term)
    return text


def add_code_mixed_column(
    df: pd.DataFrame,
    glossary: list[dict[str, Any]],
    source_col: str = "note_bn",
    target_col: str = "note_bn_cm",
) -> pd.DataFrame:
    out = df.copy()
    out[target_col] = [build_code_mixed_note(t, glossary) for t in out[source_col].astype(str).tolist()]
    return out


def format_bn_cm_examples(df: pd.DataFrame, n: int = 20) -> str:
    """Format up to `n` paired (EN, BN, BN-CM, BT-EN) examples as Markdown for pilot human sanity checks."""
    sample = df.head(n)
    lines = [
        f"# Code-Mixed Bangla (BN-CM) Sanity Check Examples (n={len(sample)})",
        "",
    ]
    for i, (_, row) in enumerate(sample.iterrows(), start=1):
        pid = row.get("patient_id", f"row_{i}")
        lines.extend(
            [
                f"## Example {i} (`{pid}`)",
                f"- **EN:** {row.get('note_en', '')}",
                f"- **BN:** {row.get('note_bn', '')}",
                f"- **BN-CM:** {row.get('note_bn_cm', '')}",
                f"- **BT-EN:** {row.get('note_bt_en', row.get('back_translation_en', ''))}",
                "",
            ]
        )
    return "\n".join(lines)
