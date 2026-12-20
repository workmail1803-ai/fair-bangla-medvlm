"""Stage 3 Training Objectives: Proposed Eq. 4.1 (CLIP + Sinkhorn OT + Cross-Lingual) and all baselines."""

from __future__ import annotations

from collections import Counter
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from fair_bangla_vlm.losses.sinkhorn import MultiAttributeSinkhornLoss


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -ctx.alpha * grad_output, None


class DemographicAdversary(nn.Module):
    """Lightweight gradient-reversal adversary for the Mutual Information baseline (`mi_lora`)."""

    def __init__(self, embed_dim: int, num_classes: int = 8) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, emb: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
        rev = _GradReverse.apply(emb.float(), alpha)
        return self.net(rev)


def clip_contrastive_loss_per_sample(
    img_emb: torch.Tensor,
    txt_emb: torch.Tensor,
    logit_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric InfoNCE CLIP loss per sample plus logit-scaled diagonal similarity scores.

    Detaching `logit_scale` on the Sinkhorn similarity scores prevents a trivial scale-collapse
    shortcut while preserving FairCLIP's logit-scale magnitude (~15-35) for meaningful OT gradients.
    """
    logits = (logit_scale * (img_emb @ txt_emb.T)).float()
    targets = torch.arange(logits.shape[0], device=logits.device)
    loss_i2t = F.cross_entropy(logits, targets, reduction="none")
    loss_t2i = F.cross_entropy(logits.T, targets, reduction="none")
    per_sample = 0.5 * (loss_i2t + loss_t2i)
    diag_scores = (logit_scale.detach() * (img_emb * txt_emb).sum(dim=-1)).float()
    return per_sample, diag_scores


def cross_lingual_consistency_loss(
    txt_en_emb: torch.Tensor,
    txt_bn_emb: torch.Tensor,
) -> torch.Tensor:
    """Eq. 4.1 third term: (1/N) * sum_i (1 - cos(t_i^en, t_i^bn))."""
    cos_sim = F.cosine_similarity(txt_en_emb.float(), txt_bn_emb.float(), dim=-1)
    return (1.0 - cos_sim).mean()


class Stage3Objective(nn.Module):
    """Unified objective supporting the proposed framework and every Table 6.2 baseline/ablation."""

    def __init__(
        self,
        method: str = "proposed",
        lambda_ot: float = 0.1,
        lambda_cl: float = 0.1,
        sinkhorn_blur: float = 0.05,
        sinkhorn_scaling: float = 0.9,
        sinkhorn_iters: int = 30,
        min_group_size: int = 2,
        variance_weight: float = 0.5,
        mi_weight: float = 0.1,
        embed_dim: int = 512,
        fairclip_attribute: str = "race",
    ) -> None:
        super().__init__()
        self.method = method.lower()
        self.lambda_ot = float(lambda_ot)
        self.lambda_cl = float(lambda_cl)
        self.variance_weight = float(variance_weight)
        self.mi_weight = float(mi_weight)
        self.fairclip_attribute = str(fairclip_attribute)

        self.sinkhorn = MultiAttributeSinkhornLoss(
            blur=sinkhorn_blur,
            scaling=sinkhorn_scaling,
            n_iters=sinkhorn_iters,
            min_group_size=min_group_size,
        )
        self.adversary = DemographicAdversary(embed_dim=embed_dim, num_classes=16) if self.method == "mi_lora" else None
        self._group_vocab: dict[str, int] = {}

    def _encode_group_ids(self, labels: list[str], device: torch.device) -> torch.Tensor:
        ids = []
        for lbl in labels:
            if lbl not in self._group_vocab:
                self._group_vocab[lbl] = len(self._group_vocab) % 16
            ids.append(self._group_vocab[lbl])
        return torch.tensor(ids, device=device, dtype=torch.long)

    def forward(
        self,
        img_emb: torch.Tensor,
        txt_en_emb: torch.Tensor,
        txt_bn_emb: torch.Tensor | None,
        logit_scale: torch.Tensor,
        batch_attributes: dict[str, list[str]],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute total training loss and scalar diagnostics for paired (or EN-only FairCLIP) mini-batch."""
        bs = img_emb.shape[0]
        loss_en_vec, scores_en = clip_contrastive_loss_per_sample(img_emb, txt_en_emb, logit_scale)

        # ADR-005 / P1-T04: FairCLIP reproduction trains strictly on EN notes with single-attribute OT
        if self.method == "fairclip_repro":
            l_clip = loss_en_vec.mean()
            target_attr = self.fairclip_attribute
            if target_attr not in batch_attributes:
                raise ValueError(
                    f"fairclip_repro requires attribute '{target_attr}' in batch_attributes (got {list(batch_attributes)})."
                )
            raw_vals = [str(v).strip() for v in batch_attributes[target_attr]]
            valid_idx = [i for i, v in enumerate(raw_vals) if v.lower() not in ("unknown", "nan", "")]
            if len(valid_idx) >= 2 * self.sinkhorn.min_group_size:
                idx_t = torch.tensor(valid_idx, device=img_emb.device, dtype=torch.long)
                valid_scores = scores_en[idx_t]
                valid_vals = [raw_vals[i] for i in valid_idx]
                l_ot, ot_details = self.sinkhorn(valid_scores, {target_attr: valid_vals})
            else:
                l_ot = torch.zeros((), device=img_emb.device, dtype=torch.float32)
                ot_details = {f"active_groups_{target_attr}": 0.0, "active_groups_total": 0.0}
            total = l_clip + self.lambda_ot * l_ot
            diag = {
                "loss_total": float(total.detach().item()),
                "loss_clip": float(l_clip.detach().item()),
                "loss_ot": float(l_ot.detach().item()),
                "loss_cl": 0.0,
                **{f"ot_{k}": v for k, v in ot_details.items()},
            }
            return total, diag

        if txt_bn_emb is None:
            raise ValueError(f"Method '{self.method}' requires paired Bangla embeddings (`txt_bn_emb`).")
        loss_bn_vec, scores_bn = clip_contrastive_loss_per_sample(img_emb, txt_bn_emb, logit_scale)

        # Paired batch concatenating EN and BN views (same image, paired notes)
        loss_vec_both = torch.cat([loss_en_vec, loss_bn_vec], dim=0)
        scores_both = torch.cat([scores_en, scores_bn], dim=0)
        paired_attrs: dict[str, list[str]] = {
            k: list(v) + list(v) for k, v in batch_attributes.items()
        }
        paired_attrs["note_language"] = ["en"] * bs + ["bn"] * bs

        # Base CLIP contrastive loss
        if self.method == "gr_lora":
            # Inverse-frequency group reweighting across race x note_language (Gu et al. [34])
            combo = [f"{r}|{l}" for r, l in zip(paired_attrs.get("race", ["u"] * (2 * bs)), paired_attrs["note_language"])]
            counts = Counter(combo)
            weights = torch.tensor(
                [1.0 / max(1, counts[c]) for c in combo],
                device=img_emb.device,
                dtype=torch.float32,
            )
            weights = weights / weights.mean()
            l_clip = (loss_vec_both * weights).mean()
        else:
            l_clip = loss_vec_both.mean()

        # Cross-lingual consistency loss
        l_cl = cross_lingual_consistency_loss(txt_en_emb, txt_bn_emb)

        # Multi-attribute Sinkhorn OT loss (always computed for diagnostic tracking in proposed/no_cl)
        use_ot = self.method in ("proposed", "no_cl", "fairclip_plus") and self.lambda_ot > 0.0
        use_cl = self.method in ("proposed", "no_ot") and self.lambda_cl > 0.0

        if use_ot:
            l_ot, ot_details = self.sinkhorn(scores_both, paired_attrs)
        else:
            with torch.no_grad():
                l_ot, ot_details = self.sinkhorn(scores_both, paired_attrs)

        total = l_clip
        if use_ot:
            total = total + self.lambda_ot * l_ot
        if use_cl:
            total = total + self.lambda_cl * l_cl

        extra_diag: dict[str, float] = {}

        if self.method == "fair_lora":
            # Loss-variance penalty across groups (Sukumaran et al. [30])
            group_means = []
            for attr_vals in paired_attrs.values():
                for g in sorted(set(attr_vals)):
                    idx = [i for i, v in enumerate(attr_vals) if v == g]
                    if len(idx) >= 2:
                        group_means.append(loss_vec_both[idx].mean())
            if len(group_means) >= 2:
                l_var = torch.stack(group_means).var(unbiased=False)
                total = total + self.variance_weight * l_var
                extra_diag["loss_var"] = float(l_var.detach().item())

        if self.method == "mi_lora" and self.adversary is not None:
            # Adversarial demographic + language penalty (FairLLaVA-style MI proxy [37])
            txt_both = torch.cat([txt_en_emb, txt_bn_emb], dim=0)
            combo = [f"{r}|{l}" for r, l in zip(paired_attrs.get("race", ["u"] * (2 * bs)), paired_attrs["note_language"])]
            g_ids = self._encode_group_ids(combo, img_emb.device)
            adv_logits = self.adversary(txt_both, alpha=1.0)
            l_mi = F.cross_entropy(adv_logits, g_ids)
            total = total + self.mi_weight * l_mi
            extra_diag["loss_mi"] = float(l_mi.detach().item())

        diag = {
            "loss_total": float(total.detach().item()),
            "loss_clip": float(l_clip.detach().item()),
            "loss_ot": float(l_ot.detach().item()),
            "loss_cl": float(l_cl.detach().item()),
            **{f"ot_{k}": v for k, v in ot_details.items()},
            **extra_diag,
        }
        return total, diag
