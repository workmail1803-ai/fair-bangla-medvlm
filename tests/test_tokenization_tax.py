"""Unit tests for P1-T12: Tokenization Tax metrics (% chars retained, fertility, plotting)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from fair_bangla_vlm.translation.tokenization_tax import (
    compute_tokenization_tax,
    plot_tokenization_tax,
)


class _FakeByteBPETokenizer:
    """Mimics CLIP-BPE: 1 token per ASCII word, 1 token per UTF-8 byte for Bangla (high Bangla tax)."""

    def encode(self, text: str, truncation: bool = False) -> list[int]:
        ids: list[int] = []
        for ch in text:
            if ord(ch) < 128:
                if ch == " ":
                    continue
                ids.append(ord(ch))
            else:
                # 3 UTF-8 bytes per Bangla character
                ids.extend(list(ch.encode("utf-8")))
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return bytes([b for b in ids if 0 <= b < 256]).decode("utf-8", errors="ignore")


class _FakeWordTokenizer:
    """Mimics multilingual SentencePiece (1 token per word across languages)."""

    def __init__(self) -> None:
        self._vocab: list[str] = []

    def encode(self, text: str, truncation: bool = False) -> list[int]:
        words = text.split()
        out = []
        for w in words:
            if w not in self._vocab:
                self._vocab.append(w)
            out.append(self._vocab.index(w))
        return out

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(self._vocab[i] for i in ids if 0 <= i < len(self._vocab))


def test_tokenization_tax_measures_truncation_and_plots(tmp_path: Path) -> None:
    df = pd.DataFrame(
        [
            {
                "note_en": "glaucoma optic disc cupping high pressure",
                "note_bn": "গ্লুকোমা অপটিক ডিস্ক কাপিং এবং উচ্চ ইন্ট্রাঅকুলার চাপ",
                "note_bn_cm": "glaucoma অপটিক ডিস্ক cupping এবং উচ্চ চাপ",
            }
            for _ in range(10)
        ]
    )
    specs = {
        "clip_bpe": {"model_id": "fake-clip", "context_limit": 40},
        "xlm_roberta": {"model_id": "fake-xlmr", "context_limit": 77},
        "siglip_i18n": {"model_id": "fake-siglip", "context_limit": 64},
    }
    loaded = {
        "clip_bpe": _FakeByteBPETokenizer(),
        "xlm_roberta": _FakeWordTokenizer(),
        "siglip_i18n": _FakeWordTokenizer(),
    }
    report = compute_tokenization_tax(df, tokenizer_specs=specs, loaded_tokenizers=loaded)
    assert report["n_notes"] == 10
    assert set(report["conditions_analyzed"]) == {"en", "bn", "bn_cm"}

    clip_en = report["tokenizers"]["clip_bpe"]["conditions"]["en"]
    clip_bn = report["tokenizers"]["clip_bpe"]["conditions"]["bn"]
    assert clip_bn["tokens_per_word"] > clip_en["tokens_per_word"]
    assert clip_bn["fertility_tax_vs_en"] > 1.5
    assert clip_bn["pct_exceeding_limit"] == 100.0
    assert clip_bn["mean_pct_chars_retained"] < 50.0
    assert clip_en["mean_pct_chars_retained"] == 100.0

    fig_path = plot_tokenization_tax(report, tmp_path / "tokenization_tax.png")
    assert fig_path.exists() and fig_path.stat().st_size > 1000
