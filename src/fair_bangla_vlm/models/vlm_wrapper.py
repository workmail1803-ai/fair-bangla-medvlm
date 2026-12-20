"""Unified CLIP (ViT-B/16), BiomedCLIP, Multilingual CLIP, and SigLIP-i18n wrapper (P1-T13)."""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms


class UnifiedCLIPWrapper(nn.Module):
    """Wraps HF `CLIPModel` or `open_clip` (including `hf-hub:` BiomedCLIP and SigLIP-i18n) behind one API."""

    def __init__(
        self,
        backend: str,
        model_id: str,
        pretrained: str | None = None,
        gradient_checkpointing: bool = True,
        image_size: int = 224,
        scoring: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = backend.lower()
        self.model_id = model_id
        self.pretrained = pretrained
        self.image_size = image_size
        self.scoring = scoring.lower()

        if self.backend == "hf_clip":
            from transformers import CLIPModel, CLIPProcessor

            self.processor = CLIPProcessor.from_pretrained(model_id)
            self.model = CLIPModel.from_pretrained(model_id)
            if gradient_checkpointing and hasattr(self.model, "gradient_checkpointing_enable"):
                self.model.gradient_checkpointing_enable()

            img_proc = self.processor.image_processor
            mean = getattr(img_proc, "image_mean", [0.48145466, 0.4578275, 0.40821073])
            std = getattr(img_proc, "image_std", [0.26862954, 0.26130258, 0.27577711])
            self.image_transform: Callable[[Image.Image], torch.Tensor] = transforms.Compose(
                [
                    transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=mean, std=std),
                ]
            )
            self.embed_dim = int(self.model.config.projection_dim)

        elif self.backend == "open_clip":
            import open_clip

            if model_id.startswith("hf-hub:"):
                model, preprocess = open_clip.create_model_from_pretrained(model_id)
            else:
                model, _, preprocess = open_clip.create_model_and_transforms(
                    model_id,
                    pretrained=pretrained,
                )
            self.model = model
            self.tokenizer = open_clip.get_tokenizer(model_id)
            if gradient_checkpointing and hasattr(self.model, "set_grad_checkpointing"):
                self.model.set_grad_checkpointing(True)
            self.image_transform = preprocess
            # Infer embedding dimension safely across CLIP, BiomedCLIP, XLM-R, and SigLIP
            text_proj = getattr(self.model, "text_projection", None)
            if isinstance(text_proj, torch.Tensor):
                self.embed_dim = int(text_proj.shape[-1])
            elif hasattr(self.model, "visual") and hasattr(self.model.visual, "output_dim"):
                self.embed_dim = int(self.model.visual.output_dim)
            elif hasattr(self.model, "embed_dim"):
                self.embed_dim = int(self.model.embed_dim)
            else:
                self.embed_dim = 512
        else:
            raise ValueError(f"Unsupported VLM backend '{backend}'. Choose 'hf_clip' or 'open_clip'.")

        # Auto-detect SigLIP sigmoid scoring when model carries `logit_bias` or 'siglip' in model_id
        if self.scoring == "auto":
            has_bias = self.get_logit_bias() is not None
            self.uses_sigmoid = has_bias or ("siglip" in model_id.lower())
        else:
            self.uses_sigmoid = self.scoring == "sigmoid"

    def _unwrap_feature_tensor(self, feat: Any) -> torch.Tensor:
        """Handle both raw tensors and Transformers BaseModelOutputWithPooling safely."""
        if isinstance(feat, torch.Tensor):
            return feat
        if hasattr(feat, "pooler_output") and feat.pooler_output is not None:
            return feat.pooler_output
        if hasattr(feat, "last_hidden_state"):
            return feat.last_hidden_state[:, 0]
        raise TypeError(f"Unexpected feature output type: {type(feat)}")

    def encode_image(self, pixel_values: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        if self.backend == "hf_clip":
            feat = self._unwrap_feature_tensor(self.model.get_image_features(pixel_values=pixel_values))
        else:
            feat = self._unwrap_feature_tensor(self.model.encode_image(pixel_values))
        return F.normalize(feat, dim=-1) if normalize else feat

    def encode_text(
        self,
        texts: list[str],
        device: torch.device,
        normalize: bool = True,
    ) -> torch.Tensor:
        if self.backend == "hf_clip":
            enc = self.processor.tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=self.model.config.text_config.max_position_embeddings,
                return_tensors="pt",
            ).to(device)
            feat = self._unwrap_feature_tensor(self.model.get_text_features(**enc))
        else:
            ctx_len = getattr(self.model, "context_length", None)
            try:
                tokens = self.tokenizer(texts, context_length=ctx_len) if ctx_len else self.tokenizer(texts)
            except TypeError:
                tokens = self.tokenizer(texts)
            tokens = tokens.to(device)
            feat = self._unwrap_feature_tensor(self.model.encode_text(tokens))
        return F.normalize(feat, dim=-1) if normalize else feat

    def get_logit_scale(self) -> torch.Tensor:
        raw = getattr(self.model, "logit_scale", None)
        if raw is None and hasattr(self.model, "base_model"):
            raw = getattr(self.model.base_model, "logit_scale", None)
        if raw is None:
            return torch.tensor(math.exp(2.6592), device=next(self.parameters()).device)
        return raw.exp().clamp(max=100.0)

    def get_logit_bias(self) -> torch.Tensor | None:
        raw = getattr(self.model, "logit_bias", None)
        if raw is None and hasattr(self.model, "base_model"):
            raw = getattr(self.model.base_model, "logit_bias", None)
        return raw

    def compute_zero_shot_probs(
        self,
        query_emb: np.ndarray,
        prompt_emb: np.ndarray,
    ) -> np.ndarray:
        """Compute binary glaucoma probability from normalized query [N, D] & [neg, pos] prompt embeddings [2, D].

        Uses SigLIP sigmoid + `logit_bias` when `self.uses_sigmoid` is True, otherwise standard CLIP softmax.
        """
        scale = float(self.get_logit_scale().detach().cpu().item())
        logits = scale * (np.asarray(query_emb, dtype=np.float64) @ np.asarray(prompt_emb, dtype=np.float64).T)
        if self.uses_sigmoid:
            bias_t = self.get_logit_bias()
            bias = float(bias_t.detach().cpu().item()) if bias_t is not None else 0.0
            sig_logits = np.clip(logits + bias, -60.0, 60.0)
            p_sig = 1.0 / (1.0 + np.exp(-sig_logits))
            # Normalized relative positive probability combining both negative & positive calibrated sigmoids
            return (p_sig[:, 1] / (p_sig[:, 0] + p_sig[:, 1] + 1e-12)).astype(np.float64)

        logits = logits - logits.max(axis=-1, keepdims=True)
        exps = np.exp(logits)
        probs = exps / exps.sum(axis=-1, keepdims=True)
        return probs[:, 1].astype(np.float64)

    def forward_paired(
        self,
        pixel_values: torch.Tensor,
        texts_en: list[str],
        texts_bn: list[str],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute normalized image, English note, and Bangla note embeddings in one step."""
        device = pixel_values.device
        img_emb = self.encode_image(pixel_values, normalize=True)
        txt_en_emb = self.encode_text(texts_en, device=device, normalize=True)
        txt_bn_emb = self.encode_text(texts_bn, device=device, normalize=True)
        logit_scale = self.get_logit_scale()
        return img_emb, txt_en_emb, txt_bn_emb, logit_scale

    @torch.inference_mode()
    def zero_shot_glaucoma_probs(
        self,
        img_emb: torch.Tensor,
        prompt_neg: str,
        prompt_pos: str,
    ) -> torch.Tensor:
        """Compute P(glaucoma | image) via zero-shot prompts (supports CLIP softmax & SigLIP sigmoid)."""
        txt_emb = self.encode_text([prompt_neg, prompt_pos], device=img_emb.device, normalize=True)
        probs = self.compute_zero_shot_probs(img_emb.float().cpu().numpy(), txt_emb.float().cpu().numpy())
        return torch.tensor(probs, device=img_emb.device, dtype=torch.float32)
