"""Stage 1 Code-Mixed Bangla (BN-CM) generator reflecting real Bangladeshi clinical notes (P1-T10, ADR-008)."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

import pandas as pd

# Common Bengali orthographic variants emitted by NMT models for core ophthalmology terms
_BN_ORTHO_VARIANTS: dict[str, list[str]] = {
    "গ্লুকোমা": ["গ্লুকোমা", "গ্লকোমা", "গ্লোকোমা", "গ্লুকোম"],
    "ক্যাটার্যাক্ট": ["ক্যাটার্যাক্ট", "ক্যাটরাক্ট", "ছানি"],
    "রেটিনা": ["রেটিনা"],
    "ইন্ট্রাঅকুলার চাপ": ["ইন্ট্রাঅকুলার চাপ", "ইন্ট্রাঅকুলার প্রেসার", "আইওপি"],
    "অপটিক নার্ভ": ["অপটিক নার্ভ", "অপটিক স্নায়ু"],
    "অপটিক ডিস্ক": ["অপটিক ডিস্ক"],
    "ভিজ্যুয়াল ফিল্ড": ["ভিজ্যুয়াল ফিল্ড", "দৃষ্টি ক্ষেত্র"],
}

# Standard Bengali inflectional case suffixes that may attach to a clinical noun
_BN_SUFFIX_RE = r"(?:এর|ের|র|কে|তে|য়ে|য়ে|টি|টা|গুলো|গুলি|সমূহ)?"


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", str(text))


def build_code_mixed_note(
    bn_text: str,
    glossary: list[dict[str, Any]],
) -> str:
    """Restore Bangla ophthalmology glossary terms to English using word-boundary-safe longest-match sentinels.

    Fixes partial-word corruption (e.g., never slices `রেটিনাল` into `retinaল`) while cleanly keeping
    attached Bengali case inflections separated by a hyphen (`গ্লুকোমার` -> `glaucoma-র`,
    `গ্লুকোমাকে` -> `glaucoma-কে`), mirroring real Bangladeshi ophthalmology writing.
    """
    pairs: list[tuple[str, str]] = []
    seen_bn: set[str] = set()
    for entry in glossary:
        if not entry.get("keep_in_en_for_cm", True):
            continue
        en_term = str(entry.get("en", "")).strip()
        bn_main = _nfc(entry.get("bn", "")).strip()
        if not en_term or not bn_main:
            continue
        variants = [bn_main] + [_nfc(v).strip() for v in entry.get("bn_variants", [])]
        variants.extend(_BN_ORTHO_VARIANTS.get(bn_main, []))
        for v in variants:
            if v and v not in seen_bn:
                seen_bn.add(v)
                pairs.append((v, en_term))

    # Sort longest Bangla term first so multi-word phrases match before single-word sub-terms
    pairs.sort(key=lambda pair: len(pair[0]), reverse=True)

    text = _nfc(bn_text)
    sentinels: list[tuple[str, str]] = []
    for idx, (bn_term, en_term) in enumerate(pairs):
        # Match ONLY at true Bengali word boundaries (no Bengali letter immediately before;
        # optional standard case suffix after, followed by non-Bengali character or end-of-string).
        pat = re.compile(rf"(?<![\u0980-\u09FF]){re.escape(bn_term)}({_BN_SUFFIX_RE})(?![\u0980-\u09FF])")
        if pat.search(text):
            token = f"__CMTERM_{idx}__"

            def _repl(m: re.Match[str], tok: str = token) -> str:
                suf = m.group(1)
                return f"{tok}-{suf}" if suf else tok

            text = pat.sub(_repl, text)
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
