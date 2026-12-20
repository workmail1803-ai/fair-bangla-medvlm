"""Unit tests for P1-T08: sentinel protection, negation/laterality checks, chrF++, LaBSE, combined flags."""

from __future__ import annotations

import numpy as np

from fair_bangla_vlm.translation.qc import (
    check_laterality_mismatch,
    check_negation_mismatch,
    check_number_preservation,
    compute_chrf_pp,
    compute_labse_cosine_batch,
    evaluate_translation_qc,
    protect_clinical_spans,
    restore_clinical_spans,
)


def test_sentinel_protection_and_restoration() -> None:
    note = "Ms. PERSON visited LOCATION on DATE_TIME with IOP 24 mmHg OD and C/D 0.85 OS; OU stable."
    prot = protect_clinical_spans(note)
    assert "PERSON" not in prot.text
    assert "DATE_TIME" not in prot.text
    assert "LOCATION" not in prot.text
    assert "24" not in prot.text
    assert "0.85" not in prot.text
    assert "OD" not in prot.text

    # Simulate MT keeping sentinels (even with lowercase mutation)
    fake_mt = prot.text.replace("visited", "পরিদর্শন করেছেন").lower()
    restored = restore_clinical_spans(fake_mt, prot.replacements)
    for expected in ("PERSON", "LOCATION", "DATE_TIME", "24", "0.85", "OD", "OS", "OU"):
        assert expected in restored


def test_negation_and_laterality_mismatch_detection() -> None:
    # Matching negation
    ok_neg = check_negation_mismatch(
        "No evidence of glaucoma in right eye.",
        "ডান চোখে গ্লুকোমার কোনো প্রমাণ নেই।",
    )
    assert ok_neg["en_negation"] is True
    assert ok_neg["bn_negation"] is True
    assert ok_neg["negation_mismatch"] is False

    # Dropped negation -> CRITICAL mismatch
    bad_neg = check_negation_mismatch(
        "No evidence of glaucoma in right eye.",
        "ডান চোখে গ্লুকোমা রয়েছে।",
    )
    assert bad_neg["negation_mismatch"] is True

    # Swapped laterality (right -> left) -> CRITICAL mismatch
    ok_lat = check_laterality_mismatch("Enlarged cupping in right eye.", "ডান চোখে কাপিং বৃদ্ধি।")
    assert ok_lat["laterality_mismatch"] is False

    bad_lat = check_laterality_mismatch("Enlarged cupping in right eye.", "বাম চোখে কাপিং বৃদ্ধি।")
    assert bad_lat["laterality_mismatch"] is True


def test_chrf_labse_and_combined_flag_rule() -> None:
    chrf_hi = compute_chrf_pp("Patient has open-angle glaucoma with IOP 22.", "Patient has open-angle glaucoma with IOP 22.")
    chrf_lo = compute_chrf_pp("Patient has open-angle glaucoma with IOP 22.", "Completely unrelated text.")
    assert chrf_hi > 95.0
    assert chrf_lo < 25.0

    # Injected mock encoder for LaBSE cosine test
    def _mock_enc(texts):
        return np.array([[1.0, 0.0] if "glaucoma" in t or "গ্লুকোমা" in t else [0.0, 1.0] for t in texts])

    cos = compute_labse_cosine_batch(["glaucoma note", "glaucoma note"], ["গ্লুকোমা নোট", "অন্য নোট"], encode_fn=_mock_enc)
    assert cos[0] == 1.0 and cos[1] == 0.0

    assert check_number_preservation("IOP 24 and CDR 0.8", "ইন্ট্রাঅকুলার চাপ ২৪ এবং অনুপাত ০.৮") is True
    assert check_number_preservation("IOP 24 and CDR 0.8", "ইন্ট্রাঅকুলার চাপ ১৪ এবং অনুপাত ০.৮") is False

    qc_bad = evaluate_translation_qc(
        en_text="No evidence of glaucoma in right eye, IOP 14.",
        bn_text="বাম চোখে গ্লুকোমা আছে, চাপ ২৪।",
        bt_en_text="Glaucoma in left eye, pressure 24.",
        bt_f1=0.35,
        glossary_score=0.5,
        labse_cosine=0.60,
        qc_cfg={"min_chrf_pp": 45.0, "min_bt_f1": 0.55, "min_labse_cosine": 0.75},
    )
    assert qc_bad.flagged is True
    assert {"number_loss", "negation_mismatch", "laterality_mismatch", "low_chrf_pp", "low_labse_cosine"}.issubset(
        set(qc_bad.flag_reasons)
    )
