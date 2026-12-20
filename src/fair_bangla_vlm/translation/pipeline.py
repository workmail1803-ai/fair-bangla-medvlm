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
    """Measure how faithfully a Bangla candidate preserves glossary terms and numeric measurements."""
    src_low = source_en.lower()
    expected = 0
    matched = 0

    for entry in glossary:
        triggers = [entry["en"]] + entry.get("aliases", [])
        if any(re.search(rf"\b{re.escape(t.lower())}\b", src_low) for t in triggers):
            weight = 2 if entry.get("critical", False) else 1
            expected += weight
            if entry["bn"] in candidate_bn:
                matched += weight

    # Penalize dropped numeric clinical measurements (critical error risk in Appendix B.2)
    src_nums = set(extract_numbers(source_en))
    tgt_nums = set(extract_numbers(candidate_bn))
    num_score = (len(src_nums & tgt_nums) / len(src_nums)) if src_nums else 1.0

    term_score = (matched / expected) if expected > 0 else 1.0
    return 0.65 * term_score + 0.35 * num_score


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

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, src_lang=src_lang) if src_lang else AutoTokenizer.from_pretrained(model_name)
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
    bt_threshold: float = 0.65,
) -> pd.DataFrame:
    """Execute dual-system translation, glossary selection, and back-translation screening."""
    glossary = load_glossary(glossary_path)
    notes_en = df["note_en"].astype(str).tolist()

    # Step 1: Primary system (BanglaNMT)
    t1 = Seq2SeqTranslator(primary_model, device=device)
    bn_primary = t1.translate_batch(notes_en, batch_size, max_source_length, max_target_length)
    t1.release()

    # Step 2: Secondary system (NLLB-200)
    t2 = Seq2SeqTranslator(
        secondary_model,
        device=device,
        src_lang=nllb_src_lang,
        tgt_lang=nllb_tgt_lang,
    )
    bn_secondary = t2.translate_batch(notes_en, batch_size, max_source_length, max_target_length)
    t2.release()

    # Step 3: Glossary-guided candidate selection
    selected_bn: list[str] = []
    selected_source: list[str] = []
    glossary_scores: list[float] = []
    for en, c1, c2 in zip(notes_en, bn_primary, bn_secondary):
        s1 = score_glossary_adherence(en, c1, glossary)
        s2 = score_glossary_adherence(en, c2, glossary)
        if s1 >= s2:
            selected_bn.append(c1)
            selected_source.append("primary")
            glossary_scores.append(round(s1, 4))
        else:
            selected_bn.append(c2)
            selected_source.append("secondary")
            glossary_scores.append(round(s2, 4))

    # Step 4: Back-translation screening (BN -> EN)
    bt = Seq2SeqTranslator(back_model, device=device)
    back_en = bt.translate_batch(selected_bn, batch_size, max_source_length, max_target_length)
    bt.release()

    bt_scores = [round(token_f1_similarity(en, b), 4) for en, b in zip(notes_en, back_en)]
    bt_flags = [
        (score < bt_threshold) or (g_score < 0.75)
        for score, g_score in zip(bt_scores, glossary_scores)
    ]

    out = df.copy()
    out["note_bn_primary"] = bn_primary
    out["note_bn_secondary"] = bn_secondary
    out["note_bn"] = selected_bn
    out["translation_selected_system"] = selected_source
    out["glossary_adherence_score"] = glossary_scores
    out["back_translation_en"] = back_en
    out["back_translation_f1"] = bt_scores
    out["back_translation_flag"] = bt_flags
    return out


def analyze_token_lengths(
    df: pd.DataFrame,
    clip_model_id: str = "openai/clip-vit-base-patch16",
    multilingual_tokenizer_id: str = "xlm-roberta-base",
    clip_limit: int = 77,
) -> dict[str, Any]:
    """Quantify English vs Bangla token lengths & truncation rates (Sec. 1.6 & Sec. 4.3.2)."""
    clip_tok = AutoTokenizer.from_pretrained(clip_model_id)
    xlmr_tok = AutoTokenizer.from_pretrained(multilingual_tokenizer_id)

    def _stats(tokenizer: Any, texts: list[str], limit: int) -> dict[str, float]:
        lens = np.array([len(tokenizer.encode(t, truncation=False)) for t in texts], dtype=np.int32)
        return {
            "mean_tokens": round(float(lens.mean()), 2),
            "median_tokens": round(float(np.median(lens)), 2),
            "p95_tokens": round(float(np.percentile(lens, 95)), 2),
            "max_tokens": int(lens.max()),
            "pct_exceeding_limit": round(float((lens > limit).mean() * 100.0), 2),
            "limit": limit,
        }

    notes_en = df["note_en"].astype(str).tolist()
    notes_bn = df["note_bn"].astype(str).tolist()
    return {
        "n_notes": len(df),
        "clip_en": _stats(clip_tok, notes_en, clip_limit),
        "clip_bn": _stats(clip_tok, notes_bn, clip_limit),
        "xlmr_en": _stats(xlmr_tok, notes_en, 512),
        "xlmr_bn": _stats(xlmr_tok, notes_bn, 512),
    }
