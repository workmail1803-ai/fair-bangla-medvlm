"""Tokenization Tax analysis across CLIP-BPE, XLM-R, and SigLIP-i18n tokenizers (P1-T12)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from transformers import AutoTokenizer

DEFAULT_TOKENIZER_SPECS: dict[str, dict[str, Any]] = {
    "clip_bpe": {
        "model_id": "openai/clip-vit-base-patch16",
        "context_limit": 77,
    },
    "xlm_roberta": {
        "model_id": "xlm-roberta-base",
        "context_limit": 77,  # OpenCLIP M-CLIP XLM-R ViT-B/32 context length
    },
    "siglip_i18n": {
        "model_id": "google/siglip-base-patch16-256-multilingual",
        "context_limit": 64,
    },
}

DEFAULT_CONDITION_COLUMNS: dict[str, str] = {
    "en": "note_en",
    "bn": "note_bn",
    "bn_cm": "note_bn_cm",
    "bt_en": "note_bt_en",
}


def _compute_single_tokenizer_condition_stats(
    tokenizer: Any,
    texts: list[str],
    context_limit: int,
) -> dict[str, float]:
    """Compute tokens/word (fertility), % exceeding limit, and % of note characters retained in window."""
    token_counts: list[int] = []
    word_counts: list[int] = []
    chars_retained_pcts: list[float] = []

    for text in texts:
        clean = " ".join(str(text).split())
        words = max(1, len(clean.split()))
        ids = tokenizer.encode(clean, truncation=False)
        n_toks = len(ids)
        token_counts.append(n_toks)
        word_counts.append(words)

        if len(clean) == 0:
            chars_retained_pcts.append(100.0)
        elif n_toks <= context_limit:
            chars_retained_pcts.append(100.0)
        else:
            truncated_ids = ids[:context_limit]
            if hasattr(tokenizer, "decode"):
                decoded = " ".join(str(tokenizer.decode(truncated_ids, skip_special_tokens=True)).split())
                retained = min(100.0, 100.0 * len(decoded) / max(1, len(clean)))
            else:
                retained = min(100.0, 100.0 * context_limit / max(1, n_toks))
            chars_retained_pcts.append(retained)

    lens = np.asarray(token_counts, dtype=np.float64)
    wds = np.asarray(word_counts, dtype=np.float64)
    ret = np.asarray(chars_retained_pcts, dtype=np.float64)
    tpw = lens / np.maximum(wds, 1.0)

    return {
        "context_limit": int(context_limit),
        "mean_tokens": round(float(lens.mean()), 2),
        "median_tokens": round(float(np.median(lens)), 2),
        "p95_tokens": round(float(np.percentile(lens, 95)), 2),
        "max_tokens": int(lens.max()) if len(lens) else 0,
        "mean_words": round(float(wds.mean()), 2),
        "tokens_per_word": round(float(tpw.mean()), 3),
        "pct_exceeding_limit": round(float((lens > context_limit).mean() * 100.0), 2),
        "mean_pct_chars_retained": round(float(ret.mean()), 2),
        "p05_pct_chars_retained": round(float(np.percentile(ret, 5)), 2),
    }


def compute_tokenization_tax(
    df: pd.DataFrame,
    tokenizer_specs: dict[str, dict[str, Any]] | None = None,
    condition_columns: dict[str, str] | None = None,
    loaded_tokenizers: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute Tokenization Tax report across CLIP-BPE, XLM-R, and SigLIP-i18n for all present conditions."""
    specs = tokenizer_specs or DEFAULT_TOKENIZER_SPECS
    cond_map = condition_columns or DEFAULT_CONDITION_COLUMNS

    active_conditions: dict[str, list[str]] = {}
    for cond, col in cond_map.items():
        if col in df.columns:
            vals = df[col].fillna("").astype(str).tolist()
            if any(v.strip() for v in vals):
                active_conditions[cond] = vals

    results_by_tokenizer: dict[str, Any] = {}
    for tok_name, spec in specs.items():
        limit = int(spec["context_limit"])
        if loaded_tokenizers is not None and tok_name in loaded_tokenizers:
            tok = loaded_tokenizers[tok_name]
        else:
            tok = AutoTokenizer.from_pretrained(spec["model_id"])

        cond_stats: dict[str, Any] = {}
        for cond, texts in active_conditions.items():
            cond_stats[cond] = _compute_single_tokenizer_condition_stats(tok, texts, limit)

        # Add fertility tax ratio relative to English (tokens_per_word_cond / tokens_per_word_en)
        en_tpw = cond_stats.get("en", {}).get("tokens_per_word")
        if en_tpw and en_tpw > 0:
            for cond, st in cond_stats.items():
                st["fertility_tax_vs_en"] = round(float(st["tokens_per_word"] / en_tpw), 3)

        results_by_tokenizer[tok_name] = {
            "model_id": spec.get("model_id", tok_name),
            "context_limit": limit,
            "conditions": cond_stats,
        }

    return {
        "n_notes": int(len(df)),
        "conditions_analyzed": list(active_conditions.keys()),
        "tokenizers": results_by_tokenizer,
    }


def plot_tokenization_tax(
    report: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Render a 2-panel Tokenization Tax figure: (A) Fertility (tokens/word) and (B) % Chars Retained."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    tok_names = list(report["tokenizers"].keys())
    conditions = report["conditions_analyzed"]
    x = np.arange(len(tok_names))
    width = 0.8 / max(1, len(conditions))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    colors = ["#264653", "#E76F51", "#2A9D8F", "#E9C46A"]

    for ci, cond in enumerate(conditions):
        offset = (ci - (len(conditions) - 1) / 2.0) * width
        tpw_vals = [
            report["tokenizers"][t]["conditions"].get(cond, {}).get("tokens_per_word", 0.0)
            for t in tok_names
        ]
        ret_vals = [
            report["tokenizers"][t]["conditions"].get(cond, {}).get("mean_pct_chars_retained", 0.0)
            for t in tok_names
        ]
        axes[0].bar(x + offset, tpw_vals, width=width, label=cond.upper(), color=colors[ci % len(colors)])
        axes[1].bar(x + offset, ret_vals, width=width, label=cond.upper(), color=colors[ci % len(colors)])

    axes[0].set_title("Tokenization Fertility (Tokens / Word)")
    axes[0].set_ylabel("Tokens per Word (lower is better)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(tok_names)
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].set_title("Note Characters Retained Within Context Window")
    axes[1].set_ylabel("% Characters Retained (higher is better)")
    axes[1].set_ylim(0, 105)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(tok_names)
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)

    fig.suptitle(f"Tokenization Tax Analysis (n={report['n_notes']} clinical summaries)")
    plt.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out
