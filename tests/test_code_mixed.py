"""Unit tests for P1-T10: Code-Mixed Bangla (BN-CM) generation and example reporting."""

from __future__ import annotations

import pandas as pd

from fair_bangla_vlm.translation.code_mixed import (
    add_code_mixed_column,
    build_code_mixed_note,
    format_bn_cm_examples,
)


def test_build_code_mixed_note_uses_longest_match_and_respects_flag() -> None:
    glossary = [
        {"en": "glaucoma", "bn": "গ্লুকোমা", "keep_in_en_for_cm": True},
        {"en": "primary open-angle glaucoma", "bn": "প্রাথমিক ওপেন-অ্যাঙ্গেল গ্লুকোমা", "keep_in_en_for_cm": True},
        {"en": "cup-to-disc ratio", "bn": "কাপ-টু-ডিস্ক অনুপাত", "keep_in_en_for_cm": True},
        {"en": "right eye", "bn": "ডান চোখ", "keep_in_en_for_cm": False},
    ]
    bn = "ডান চোখে কাপ-টু-ডিস্ক অনুপাত ০.৮ সহ প্রাথমিক ওপেন-অ্যাঙ্গেল গ্লুকোমা রয়েছে।"
    cm = build_code_mixed_note(bn, glossary)

    assert "primary open-angle glaucoma" in cm
    assert "cup-to-disc ratio" in cm
    # Everyday anatomy with keep_in_en_for_cm=False stays in Bangla
    assert "ডান চোখ" in cm
    assert "right eye" not in cm
    # Surrounding Bangla grammar preserved
    assert "রয়েছে।" in cm


def test_add_code_mixed_column_and_format_20_examples() -> None:
    glossary = [{"en": "glaucoma", "bn": "গ্লুকোমা"}]
    df = pd.DataFrame(
        [
            {"patient_id": f"p{i}", "note_en": "glaucoma", "note_bn": "গ্লুকোমা রোগী", "note_bt_en": "glaucoma patient"}
            for i in range(25)
        ]
    )
    out = add_code_mixed_column(df, glossary)
    assert "note_bn_cm" in out.columns
    assert out["note_bn_cm"].iloc[0] == "glaucoma রোগী"

    md = format_bn_cm_examples(out, n=20)
    assert "n=20" in md
    assert "## Example 20" in md
    assert "## Example 21" not in md


def test_code_mixed_word_boundaries_and_inflections() -> None:
    glossary = [
        {"en": "retina", "bn": "রেটিনা", "keep_in_en_for_cm": True},
        {"en": "glaucoma", "bn": "গ্লুকোমা", "keep_in_en_for_cm": True},
    ]
    bn = "রোগীর রেটিনাল ইস্কিমিয়া এবং রেটিনার সমস্যা ও গ্লকোমাকে নির্দেশ করে।"
    cm = build_code_mixed_note(bn, glossary)
    # Must NEVER slice 'রেটিনাল' into 'retinaল'
    assert "রেটিনাল" in cm
    assert "retinaল" not in cm
    # Must preserve inflections cleanly with hyphen and match spelling variant 'গ্লকোমা'
    assert "retina-র" in cm
    assert "glaucoma-কে" in cm
