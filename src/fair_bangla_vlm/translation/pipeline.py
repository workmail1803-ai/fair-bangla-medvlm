"""Stage 1.2 Translation Pipeline: Glossary + BanglaNMT + NLLB-200 + Back-Translation + Token Analysis."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from fair_bangla_vlm.translation.code_mixed import _BN_ORTHO_VARIANTS, build_code_mixed_note
from fair_bangla_vlm.translation.qc import (
    check_laterality_mismatch,
    check_negation_mismatch,
    compute_labse_cosine_batch,
    evaluate_translation_qc,
    has_unrestored_sentinel,
    protect_clinical_spans,
    restore_clinical_spans,
)


def load_glossary(glossary_path: str | Path) -> list[dict[str, Any]]:
    with Path(glossary_path).open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("terms", [])


def extract_numbers(text: str) -> list[str]:
    """Extract clinical numbers (e.g., IOP 24, C/D 0.8) converting Bengali digits to ASCII."""
    bn_to_en = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
    normalized = text.translate(bn_to_en)
    return re.findall(r"\d+(?:\.\d+)?", normalized)


def score_glossary_adherence(source_en: str, candidate_bn: str, glossary: list[dict[str, Any]]) -> float:
    """Measure how faithfully a Bangla candidate preserves glossary terms and numeric measurements.

    Accepts standard Bengali orthographic variants and exact English clinical abbreviations/terms
    (e.g., `IOP`, `OCT`, `HVF`, `glaucoma`) when preserved natively in clinical Bangla notes.
    """
    import unicodedata

    src_low = source_en.lower()
    cand_nfc = unicodedata.normalize("NFC", str(candidate_bn))
    cand_low = cand_nfc.lower()
    expected = 0
    matched = 0

    for entry in glossary:
        triggers = [entry["en"]] + entry.get("aliases", [])
        if any(re.search(rf"\b{re.escape(t.lower())}\b", src_low) for t in triggers):
            weight = 2 if entry.get("critical", False) else 1
            expected += weight
            bn_main = unicodedata.normalize("NFC", str(entry["bn"]))
            bn_cands = [bn_main] + [
                unicodedata.normalize("NFC", str(v)) for v in entry.get("bn_variants", [])
            ] + _BN_ORTHO_VARIANTS.get(bn_main, [])
            if any(v and v in cand_nfc for v in bn_cands) or any(
                re.search(rf"\b{re.escape(t.lower())}\b", cand_low) for t in triggers if len(t) >= 2
            ):
                matched += weight

    # Penalize dropped numeric clinical measurements (critical error risk in Appendix B.2)
    src_nums = set(extract_numbers(source_en))
    tgt_nums = set(extract_numbers(cand_nfc))
    num_score = (len(src_nums & tgt_nums) / len(src_nums)) if src_nums else 1.0

    term_score = (matched / expected) if expected > 0 else 1.0
    return 0.65 * term_score + 0.35 * num_score


def _candidate_selection_score(
    source_en: str,
    candidate_bn: str,
    glossary: list[dict[str, Any]],
    placeholders: list[str],
) -> tuple[float, float]:
    """Return `(selection_score, glossary_score)` incorporating clinical safety penalties."""
    g_score = score_glossary_adherence(source_en, candidate_bn, glossary)
    sel = g_score
    if has_unrestored_sentinel(candidate_bn):
        sel -= 0.50
    for ph in placeholders:
        if ph not in candidate_bn:
            sel -= 0.25
    if check_negation_mismatch(source_en, candidate_bn)["negation_mismatch"]:
        sel -= 0.20
    if check_laterality_mismatch(source_en, candidate_bn)["laterality_mismatch"]:
        sel -= 0.15
    # Penalize spurious non-source ASCII tokens (e.g., BanglaT5 hallucinations like 'DrDeramus')
    src_ascii = set(re.findall(r"[A-Za-z]{4,}", source_en.lower()))
    bn_ascii = set(re.findall(r"[A-Za-z]{4,}", candidate_bn.lower()))
    spurious_ascii = bn_ascii - src_ascii - {"person", "location", "date", "time"}
    if spurious_ascii:
        sel -= 0.25
    return sel, g_score


def token_f1_similarity(ref_en: str, back_en: str) -> float:
    """Fast lexical F1 between original English note and back-translated English note."""
    tok_ref = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", ref_en.lower())
    tok_bt = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", back_en.lower())
    if not tok_ref or not tok_bt:
        return 0.0
    ref_set = set(tok_ref)
    bt_set = set(tok_bt)
    overlap = len(ref_set & bt_set)
    if overlap == 0:
        return 0.0
    prec = overlap / len(bt_set)
    rec = overlap / len(ref_set)
    return 2 * prec * rec / (prec + rec)


class Seq2SeqTranslator:
    """VRAM-friendly FP16 batched translator for BanglaNMT and NLLB-200."""

    def __init__(
        self,
        model_name: str,
        device: torch.device,
        src_lang: str | None = None,
        tgt_lang: str | None = None,
        use_fp16: bool = True,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang

        tok_kwargs: dict[str, Any] = {"src_lang": src_lang} if src_lang else {}
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, **tok_kwargs)
        except Exception:  # noqa: BLE001
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False, **tok_kwargs)
        dtype = torch.float16 if (use_fp16 and device.type == "cuda") else torch.float32
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name, torch_dtype=dtype).to(device)
        self.model.eval()

    @torch.inference_mode()
    def translate_batch(
        self,
        texts: list[str],
        batch_size: int = 32,
        max_source_length: int = 256,
        max_target_length: int = 256,
    ) -> list[str]:
        outputs: list[str] = []
        forced_bos_id = None
        if self.tgt_lang and hasattr(self.tokenizer, "convert_tokens_to_ids"):
            forced_bos_id = self.tokenizer.convert_tokens_to_ids(self.tgt_lang)

        for start in tqdm(range(0, len(texts), batch_size), desc=f"Translating [{self.model_name}]"):
            batch = texts[start : start + batch_size]
            enc = self.tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_source_length,
            ).to(self.device)
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_target_length,
                "num_beams": 4,
            }
            if forced_bos_id is not None and forced_bos_id != self.tokenizer.unk_token_id:
                gen_kwargs["forced_bos_token_id"] = forced_bos_id
            gen_ids = self.model.generate(**enc, **gen_kwargs)
            decoded = self.tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
            outputs.extend([d.strip() for d in decoded])
        return outputs

    def release(self) -> None:
        """Free GPU VRAM before loading the next translation model on Colab T4."""
        del self.model
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


def run_translation_pipeline(
    df: pd.DataFrame,
    glossary_path: str | Path,
    primary_model: str,
    secondary_model: str,
    back_model: str,
    device: torch.device,
    batch_size: int = 32,
    max_source_length: int = 256,
    max_target_length: int = 256,
    nllb_src_lang: str = "eng_Latn",
    nllb_tgt_lang: str = "ben_Beng",
    bt_threshold: float = 0.55,
    qc_cfg: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Execute protected dual-system translation, glossary selection, back-translation & P1-T08 QC."""
    glossary = load_glossary(glossary_path)
    notes_en = df["note_en"].astype(str).tolist()
    effective_qc = dict(qc_cfg or {})
    effective_qc.setdefault("min_bt_f1", bt_threshold)

    # Protect placeholders (PERSON/DATE_TIME/LOCATION) and OD/OS/OU with pure-digit tags;
    # keep clinical numbers native so NMT preserves digits cleanly without sentinel transliteration.
    protected_objs = [protect_clinical_spans(t, protect_numbers=False) for t in notes_en]
    protected_inputs = [p.text for p in protected_objs]

    # Step 1: Primary system (BanglaNMT)
    t1 = Seq2SeqTranslator(primary_model, device=device)
    bn_primary_raw = t1.translate_batch(protected_inputs, batch_size, max_source_length, max_target_length)
    t1.release()
    bn_primary = [restore_clinical_spans(t, p.replacements) for t, p in zip(bn_primary_raw, protected_objs)]

    # Step 2: Secondary system (NLLB-200)
    t2 = Seq2SeqTranslator(
        secondary_model,
        device=device,
        src_lang=nllb_src_lang,
        tgt_lang=nllb_tgt_lang,
    )
    bn_secondary_raw = t2.translate_batch(protected_inputs, batch_size, max_source_length, max_target_length)
    t2.release()
    bn_secondary = [restore_clinical_spans(t, p.replacements) for t, p in zip(bn_secondary_raw, protected_objs)]

    # Step 3: Clinical-safety + glossary-guided candidate selection (ties favor NLLB-200 secondary)
    selected_bn: list[str] = []
    selected_source: list[str] = []
    glossary_scores: list[float] = []
    for en, p_obj, c1, c2 in zip(notes_en, protected_objs, bn_primary, bn_secondary):
        phs = [v for v in p_obj.replacements.values() if v in ("PERSON", "DATE_TIME", "LOCATION")]
        sel1, g1 = _candidate_selection_score(en, c1, glossary, phs)
        sel2, g2 = _candidate_selection_score(en, c2, glossary, phs)
        if sel2 >= sel1:
            selected_bn.append(c2)
            selected_source.append("secondary")
            glossary_scores.append(round(g2, 4))
        else:
            selected_bn.append(c1)
            selected_source.append("primary")
            glossary_scores.append(round(g1, 4))

    # Step 4: Back-translation screening (BN -> EN)
    bt = Seq2SeqTranslator(back_model, device=device)
    back_en = bt.translate_batch(selected_bn, batch_size, max_source_length, max_target_length)
    bt.release()

    # Step 5: Optional LaBSE cross-lingual semantic cosine similarity
    labse_scores: list[float | None]
    if effective_qc.get("use_labse", False):
        try:
            labse_scores = list(
                compute_labse_cosine_batch(
                    notes_en,
                    selected_bn,
                    model_name=str(effective_qc.get("labse_model", "sentence-transformers/LaBSE")),
                    batch_size=max(32, batch_size),
                )
            )
        except ImportError:
            labse_scores = [None] * len(notes_en)
    else:
        labse_scores = [None] * len(notes_en)

    # Step 6: Full P1-T08 automated QC evaluation
    bt_scores = [round(token_f1_similarity(en, b), 4) for en, b in zip(notes_en, back_en)]
    qc_results = [
        evaluate_translation_qc(
            en_text=en,
            bn_text=bn,
            bt_en_text=b,
            bt_f1=f1,
            glossary_score=gs,
            labse_cosine=lc,
            qc_cfg=effective_qc,
        )
        for en, bn, b, f1, gs, lc in zip(notes_en, selected_bn, back_en, bt_scores, glossary_scores, labse_scores)
    ]

    out = df.copy()
    out["note_bn_primary"] = bn_primary
    out["note_bn_secondary"] = bn_secondary
    out["note_bn"] = selected_bn
    out["note_bn_cm"] = [build_code_mixed_note(t, glossary) for t in selected_bn]
    out["note_bt_en"] = back_en
    out["translation_selected_system"] = selected_source
    out["glossary_adherence_score"] = glossary_scores
    out["back_translation_en"] = back_en
    out["back_translation_f1"] = bt_scores
    out["qc_bt_chrf_pp"] = [r.bt_chrf_pp for r in qc_results]
    out["qc_labse_cosine"] = [r.labse_cosine for r in qc_results]
    out["qc_number_preserved"] = [r.number_preserved for r in qc_results]
    out["qc_en_negation"] = [r.en_negation for r in qc_results]
    out["qc_bn_negation"] = [r.bn_negation for r in qc_results]
    out["qc_negation_mismatch"] = [r.negation_mismatch for r in qc_results]
    out["qc_laterality_mismatch"] = [r.laterality_mismatch for r in qc_results]
    out["qc_flag_reasons"] = [";".join(r.flag_reasons) for r in qc_results]
    out["back_translation_flag"] = [r.flagged for r in qc_results]
    return out


def analyze_token_lengths(
    df: pd.DataFrame,
    clip_model_id: str = "openai/clip-vit-base-patch16",
    multilingual_tokenizer_id: str = "xlm-roberta-base",
    siglip_tokenizer_id: str = "google/siglip-base-patch16-256-multilingual",
    clip_limit: int = 77,
    xlmr_limit: int = 77,
    siglip_limit: int = 64,
) -> dict[str, Any]:
    """Quantify Tokenization Tax across CLIP-BPE, XLM-R, and SigLIP-i18n tokenizers (P1-T12)."""
    from fair_bangla_vlm.translation.tokenization_tax import compute_tokenization_tax

    specs = {
        "clip_bpe": {"model_id": clip_model_id, "context_limit": clip_limit},
        "xlm_roberta": {"model_id": multilingual_tokenizer_id, "context_limit": xlmr_limit},
        "siglip_i18n": {"model_id": siglip_tokenizer_id, "context_limit": siglip_limit},
    }
    return compute_tokenization_tax(df, tokenizer_specs=specs)
