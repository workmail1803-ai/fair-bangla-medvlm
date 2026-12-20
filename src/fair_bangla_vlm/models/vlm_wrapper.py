"""Unified CLIP (ViT-B/16) and Multilingual CLIP wrapper optimized for Colab T4 VRAM."""

from __future__ import annotations

import math
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms


class UnifiedCLIPWrapper(nn.Module):
    """Wraps Hugging Face `CLIPModel` or `open_clip` models behind one clean API."""

    def __init__(
        self,
        backend: str,
        model_id: str,
        pretrained: str | None = None,
        gradient_checkpointing: bool = True,
        image_size: int = 224,
    ) -> None:
        super().__init__()
        self.backend = backend.lower()
        self.model_id = model_id
        self.pretrained = pretrained
        self.image_size = image_size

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

            model, _, preprocess = open_clip.create_model_and_transforms(
                model_id,
                pretrained=pretrained,
            )
            self.model = model
            self.tokenizer = open_clip.get_tokenizer(model_id)
            if gradient_checkpointing and hasattr(self.model, "set_grad_checkpointing"):
                self.model.set_grad_checkpointing(True)
            self.image_transform = preprocess
            # Infer embedding dimension safely
            text_proj = getattr(self.model, "text_projection", None)
            if isinstance(text_proj, torch.Tensor):
                self.embed_dim = int(text_proj.shape[-1])
            elif hasattr(self.model, "visual") and hasattr(self.model.visual, "output_dim"):
                self.embed_dim = int(self.model.visual.output_dim)
            else:
                self.embed_dim = 512
        else:
            raise ValueError(f"Unsupported VLM backend '{backend}'. Choose 'hf_clip' or 'open_clip'.")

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
            tokens = self.tokenizer(texts).to(device)
            feat = self._unwrap_feature_tensor(self.model.encode_text(tokens))
        return F.normalize(feat, dim=-1) if normalize else feat

    def get_logit_scale(self) -> torch.Tensor:
        raw = getattr(self.model, "logit_scale", None)
        if raw is None and hasattr(self.model, "base_model"):
            raw = getattr(self.model.base_model, "logit_scale", None)
        if raw is None:
            return torch.tensor(math.exp(2.6592), device=next(self.parameters()).device)
        return raw.exp().clamp(max=100.0)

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
        """Compute P(glaucoma | image) via zero-shot CLIP prompts."""
        txt_emb = self.encode_text([prompt_neg, prompt_pos], device=img_emb.device, normalize=True)
        logits = self.get_logit_scale() * (img_emb @ txt_emb.T)
        return torch.softmax(logits.float(), dim=-1)[:, 1]
