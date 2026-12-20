"""ViT Grad-CAM visual attribution for SLO fundus images (Sec. 4.4 & Selvaraju et al. [8])."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from fair_bangla_vlm.models.vlm_wrapper import UnifiedCLIPWrapper


def compute_vit_gradcam(
    wrapper: UnifiedCLIPWrapper,
    pixel_values: torch.Tensor,
    target_text: str,
    device: torch.device,
) -> np.ndarray:
    """Compute a 2D Grad-CAM saliency map over ViT patch tokens for a glaucoma prompt."""
    wrapper.eval()
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    # Locate the final vision encoder transformer block LayerNorm
    target_layer = None
    for name, module in wrapper.model.named_modules():
        if "vision_model.encoder.layers" in name and name.endswith("layer_norm1"):
            target_layer = module
        elif "visual.transformer.resblocks" in name and name.endswith("ln_1"):
            target_layer = module
    if target_layer is None:
        raise RuntimeError("Could not locate ViT LayerNorm hook target for Grad-CAM.")

    h_fwd = target_layer.register_forward_hook(lambda _m, _i, out: activations.append(out))
    h_bwd = target_layer.register_full_backward_hook(lambda _m, _gi, go: gradients.append(go[0]))

    try:
        pix = pixel_values.to(device).requires_grad_(True)
        with torch.enable_grad():
            img_emb = wrapper.encode_image(pix, normalize=True)
            txt_emb = wrapper.encode_text([target_text], device=device, normalize=True)
            score = (img_emb * txt_emb).sum()
            wrapper.zero_grad(set_to_none=True)
            score.backward()

        act = activations[0].detach()  # [1, seq, dim] or [seq, 1, dim]
        grad = gradients[0].detach()
        if act.ndim == 3 and act.shape[0] != 1 and act.shape[1] == 1:
            act = act.transpose(0, 1)
            grad = grad.transpose(0, 1)

        # Drop CLS token and reshape patch grid
        patch_act = act[0, 1:, :]
        patch_grad = grad[0, 1:, :]
        weights = patch_grad.mean(dim=0, keepdim=True)
        cam = F.relu((patch_act * weights).sum(dim=-1))

        grid_size = int(math.sqrt(cam.shape[0]))
        cam_2d = cam[: grid_size * grid_size].reshape(1, 1, grid_size, grid_size)
        cam_up = F.interpolate(cam_2d, size=pix.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam_np = cam_up.cpu().numpy()
        cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min() + 1e-8)
        return cam_np
    finally:
        h_fwd.remove()
        h_bwd.remove()


def save_gradcam_overlay(
    original_pil: Image.Image,
    cam_map: np.ndarray,
    output_path: str | Path,
    title: str = "ViT Grad-CAM",
) -> Path:
    """Render and save fundus image alongside its Grad-CAM heatmap overlay."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img_arr = np.asarray(original_pil.resize((cam_map.shape[1], cam_map.shape[0])))

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(img_arr)
    axes[0].set_title("SLO Fundus")
    axes[0].axis("off")

    axes[1].imshow(img_arr)
    axes[1].imshow(cam_map, cmap="jet", alpha=0.45)
    axes[1].set_title(title)
    axes[1].axis("off")

    plt.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
