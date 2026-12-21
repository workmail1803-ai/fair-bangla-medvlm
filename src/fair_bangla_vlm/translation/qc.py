"""Stage 1 Translation QC: sentinel protection, negation/laterality checks, chrF++, LaBSE, combined flags (P1-T08)."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass
from typing import Any, Callable, Sequence

import numpy as np

try:
    import sacrebleu
except ImportError:
    sacrebleu = None

# De-identification placeholders, eye laterality abbreviations, and numeric clinical values
_PLACEHOLDER_RE = re.compile(r"\b(PERSON|DATE_TIME|LOCATION)\b")
_EYE_ABBREV_RE = re.compile(r"\b(OD|OS|OU)\b")
_NUMBER_RE = re.compile(r"\b\d+(?:[./:-]\d+)?\b")

# Negation cues (clinical safety: reversing glaucoma presence is a critical error)
_EN_NEGATION_RE = re.compile(
    r"\b(?:no|not|without|denies|denied|declined|negative|ruled\s+out|non-glaucom\w*|"
    r"absence\s+of|neither|none|never|cannot|unremarkable|clear\s+of|\w+n['’]t)\b",
    re.IGNORECASE,
)
_BN_NEGATION_RE = re.compile(
    r"(?:(?:^|[\s,.;:।(])(?:না|নেই|নাই|নয়|নহে|নন|নই|বিহীন|ছাড়া|ব্যতীত|নেতিবাচক|অনুপস্থিত)(?=$|[\s।,.!?;:)])|"
    r"(?:হয়|যায়|করে|করেন|দেখে|দেখেন|দেখায়|পাওয়া|পায়|পারে|পারেন|ছিল|বলে|রয়ে|থাকে|থাকেন|আসে|দেওয়া|নেওয়া|মনে\s+হয়)নি(?=$|[\s।,.!?;:)])|"
    r"বিহীন|ছাড়া|নেই|নাই|কোনো\s+প্রমাণ\s+নেই|কোনো\s+লক্ষণ\s+নেই)"
)

# Laterality cues (critical clinical safety: swapping right vs left eye)
_EN_RIGHT_RE = re.compile(r"\b(?:right\s+eye|right|od)\b", re.IGNORECASE)
_EN_LEFT_RE = re.compile(r"\b(?:left\s+eye|left|os)\b", re.IGNORECASE)
_EN_BOTH_RE = re.compile(r"\b(?:both\s+eyes|bilateral|ou)\b", re.IGNORECASE)

_BN_RIGHT_RE = re.compile(r"(?:ডান|\bOD\b)", re.IGNORECASE)
_BN_LEFT_RE = re.compile(r"(?:বাম|\bOS\b)", re.IGNORECASE)
_BN_BOTH_RE = re.compile(r"(?:উভয়|দুই\s*চোখ|দ্বিপাক্ষিক|\bOU\b)", re.IGNORECASE)

_BN_TO_EN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_EN_TO_BN_DIGITS = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")
_SENTINEL_LEAK_RE = re.compile(r"(?:\[\s*[9৯][9৯]\d\d\s*\]|জেডএক্স|জিএক্স|ZX(?:PH|EYE|NUM)\d+XZ)", re.IGNORECASE)


@dataclass
class ProtectedText:
    text: str
    replacements: dict[str, str]


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", str(text))


def protect_clinical_spans(text: str, protect_numbers: bool = True) -> ProtectedText:
    """Replace placeholders (PERSON/DATE_TIME/LOCATION), OD/OS/OU, and optionally numbers with pure-digit sentinels.

    Uses pure-digit bracket tokens (`[9900]`, `[9901]`, ...) with zero Latin letters so neural MT models
    (BanglaT5, NLLB-200) never phonetically transliterate sentinel letters into Bengali script.
    In full Stage 1 MT (`pipeline.py`), `protect_numbers=False` lets NMT copy clinical numbers natively
    while still protecting PERSON/DATE_TIME/LOCATION and OD/OS/OU.
    """
    mapping: dict[str, str] = {}
    counter = 0

    def _sub(match: re.Match[str]) -> str:
        nonlocal counter
        code = 9900 + counter
        token = f"[{code}]"
        mapping[token] = match.group(0)
        counter += 1
        return token

    patterns = [_PLACEHOLDER_RE.pattern, _EYE_ABBREV_RE.pattern]
    if protect_numbers:
        patterns.append(_NUMBER_RE.pattern)
    combined_re = re.compile("|".join(f"(?:{p})" for p in patterns))
    protected = combined_re.sub(_sub, str(text))
    return ProtectedText(text=protected, replacements=mapping)


def restore_clinical_spans(translated_text: str, replacements: dict[str, str]) -> str:
    """Restore pure-digit sentinel tokens (whether ASCII `[9900]` or Bengali `[৯৯০০]`) back to original spans."""
    restored = _nfc(translated_text)
    for token, original in replacements.items():
        digits = token.strip("[]")
        bn_digits = digits.translate(_EN_TO_BN_DIGITS)
        # Match [9900], [ 9900 ], [৯৯০০], (9900), or bare 9900/৯৯০০ if brackets were stripped by NMT
        pat = re.compile(
            rf"(?:[\[\(]\s*(?:{re.escape(digits)}|{re.escape(bn_digits)})\s*[\]\)]|"
            rf"(?<!\d)(?:{re.escape(digits)}|{re.escape(bn_digits)})(?!\d))"
        )
        restored = pat.sub(original, restored)
    return restored


def has_unrestored_sentinel(text: str) -> bool:
    """Return True if any sentinel token or transliterated sentinel artifact leaked into the output."""
    return bool(_SENTINEL_LEAK_RE.search(_nfc(text)))


def extract_ascii_numbers(text: str) -> set[str]:
    normalized = str(text).translate(_BN_TO_EN_DIGITS)
    return set(re.findall(r"\d+(?:\.\d+)?", normalized))


def check_number_preservation(en_text: str, bn_text: str) -> bool:
    src = extract_ascii_numbers(en_text)
    if not src:
        return True
    tgt = extract_ascii_numbers(bn_text)
    return src.issubset(tgt)


def has_en_negation(text: str) -> bool:
    return bool(_EN_NEGATION_RE.search(_nfc(text)))


def has_bn_negation(text: str) -> bool:
    return bool(_BN_NEGATION_RE.search(_nfc(text)))


def check_negation_mismatch(en_text: str, bn_text: str) -> dict[str, bool]:
    en_neg = has_en_negation(en_text)
    bn_neg = has_bn_negation(bn_text)
    return {
        "en_negation": en_neg,
        "bn_negation": bn_neg,
        "negation_mismatch": en_neg != bn_neg,
    }


def extract_laterality(text: str, lang: str) -> set[str]:
    s = _nfc(text)
    sides: set[str] = set()
    if lang == "en":
        if _EN_RIGHT_RE.search(s):
            sides.add("right")
        if _EN_LEFT_RE.search(s):
            sides.add("left")
        if _EN_BOTH_RE.search(s):
            sides.add("both")
    else:
        if _BN_RIGHT_RE.search(s):
            sides.add("right")
        if _BN_LEFT_RE.search(s):
            sides.add("left")
        if _BN_BOTH_RE.search(s):
            sides.add("both")
    return sides


def check_laterality_mismatch(en_text: str, bn_text: str) -> dict[str, Any]:
    en_sides = extract_laterality(en_text, "en")
    bn_sides = extract_laterality(bn_text, "bn")
    # If EN says "both" and BN says both "right" and "left", treat as equivalent
    if en_sides == {"both"} and bn_sides == {"right", "left"}:
        mismatch = False
    elif en_sides == {"right", "left"} and bn_sides == {"both"}:
        mismatch = False
    else:
        mismatch = en_sides != bn_sides
    return {
        "en_laterality": sorted(en_sides),
        "bn_laterality": sorted(bn_sides),
        "laterality_mismatch": mismatch,
    }


def compute_chrf_pp(reference_en: str, hypothesis_en: str) -> float:
    """Compute sentence-level chrF++ (word_order=2) via sacrebleu (0..100 scale)."""
    if sacrebleu is None:
        raise ImportError("sacrebleu is required for chrF++ scoring. Install with `pip install sacrebleu`.")
    score = sacrebleu.sentence_chrf(str(hypothesis_en), [str(reference_en)], word_order=2)
    return round(float(score.score), 4)


def compute_labse_cosine_batch(
    texts_a: Sequence[str],
    texts_b: Sequence[str],
    model_name: str = "sentence-transformers/LaBSE",
    batch_size: int = 64,
    encode_fn: Callable[[Sequence[str]], np.ndarray] | None = None,
) -> list[float]:
    """Compute paired cosine similarity using LaBSE (or an injected encode_fn for fast tests)."""
    if encode_fn is None:
        from sentence_transformers import SentenceTransformer

        st_model = SentenceTransformer(model_name)
        emb_a = st_model.encode(list(texts_a), batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
        emb_b = st_model.encode(list(texts_b), batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
    else:
        emb_a = np.asarray(encode_fn(texts_a), dtype=np.float32)
        emb_b = np.asarray(encode_fn(texts_b), dtype=np.float32)
        emb_a = emb_a / (np.linalg.norm(emb_a, axis=-1, keepdims=True) + 1e-12)
        emb_b = emb_b / (np.linalg.norm(emb_b, axis=-1, keepdims=True) + 1e-12)

    sims = (emb_a * emb_b).sum(axis=-1)
    return [round(float(x), 4) for x in sims]


@dataclass
class QCResult:
    number_preserved: bool
    en_negation: bool
    bn_negation: bool
    negation_mismatch: bool
    laterality_mismatch: bool
    bt_chrf_pp: float
    bt_f1: float
    glossary_score: float
    labse_cosine: float | None
    flagged: bool
    flag_reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_translation_qc(
    en_text: str,
    bn_text: str,
    bt_en_text: str,
    bt_f1: float,
    glossary_score: float,
    labse_cosine: float | None = None,
    qc_cfg: dict[str, Any] | None = None,
) -> QCResult:
    """Apply all P1-T08 translation QC checks and config-driven combined flag rules."""
    cfg = qc_cfg or {}
    min_chrf = float(cfg.get("min_chrf_pp", 45.0))
    min_f1 = float(cfg.get("min_bt_f1", 0.55))
    min_labse = float(cfg.get("min_labse_cosine", 0.75))
    min_gloss = float(cfg.get("min_glossary_score", 0.75))
    flag_neg = bool(cfg.get("flag_on_negation_mismatch", True))
    flag_lat = bool(cfg.get("flag_on_laterality_mismatch", True))
    flag_num = bool(cfg.get("flag_on_number_loss", True))

    num_ok = check_number_preservation(en_text, bn_text)
    neg = check_negation_mismatch(en_text, bn_text)
    lat = check_laterality_mismatch(en_text, bn_text)
    chrf = compute_chrf_pp(en_text, bt_en_text)

    reasons: list[str] = []
    if flag_num and not num_ok:
        reasons.append("number_loss")
    if flag_neg and neg["negation_mismatch"]:
        reasons.append("negation_mismatch")
    if flag_lat and lat["laterality_mismatch"]:
        reasons.append("laterality_mismatch")
    if chrf < min_chrf:
        reasons.append("low_chrf_pp")
    if bt_f1 < min_f1:
        reasons.append("low_bt_f1")
    if glossary_score < min_gloss:
        reasons.append("low_glossary")
    if labse_cosine is not None and labse_cosine < min_labse:
        reasons.append("low_labse_cosine")

    return QCResult(
        number_preserved=num_ok,
        en_negation=neg["en_negation"],
        bn_negation=neg["bn_negation"],
        negation_mismatch=neg["negation_mismatch"],
        laterality_mismatch=lat["laterality_mismatch"],
        bt_chrf_pp=chrf,
        bt_f1=round(float(bt_f1), 4),
        glossary_score=round(float(glossary_score), 4),
        labse_cosine=round(float(labse_cosine), 4) if labse_cosine is not None else None,
        flagged=len(reasons) > 0,
        flag_reasons=reasons,
    )
