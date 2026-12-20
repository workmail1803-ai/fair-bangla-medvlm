"""Unit tests for P1-T04: fairclip_repro baseline (EN-only, single-attribute OT, ADR-005 config)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from fair_bangla_vlm.losses.objectives import Stage3Objective
from fair_bangla_vlm.utils.config import load_config


def test_fairclip_repro_ignores_bn_notes_and_uses_single_attribute() -> None:
    torch.manual_seed(0)
    img = F.normalize(torch.randn(12, 16), dim=-1).requires_grad_(True)
    txt_en = F.normalize(torch.randn(12, 16), dim=-1).requires_grad_(True)
    # Poisoned BN embeddings (NaN) must never be touched by fairclip_repro
    txt_bn_poison = torch.full((12, 16), float("nan"), requires_grad=True)
    scale = torch.tensor(15.0)
    attrs = {
        "race": ["asian"] * 4 + ["black"] * 4 + ["white"] * 4,
        "gender": ["female"] * 6 + ["male"] * 6,
    }

    obj = Stage3Objective(
        method="fairclip_repro",
        lambda_ot=0.1,
        lambda_cl=1.0,
        fairclip_attribute="race",
        min_group_size=2,
    )
    loss_a, diag_a = obj(img, txt_en, None, scale, attrs)
    loss_b, diag_b = obj(img, txt_en, txt_bn_poison, scale, attrs)

    assert torch.isfinite(loss_a)
    assert torch.allclose(loss_a, loss_b)
    assert diag_a["loss_cl"] == 0.0
    assert "ot_race" in diag_a
    assert "ot_gender" not in diag_a
    assert "ot_note_language" not in diag_a

    loss_b.backward()
    assert img.grad is not None and torch.isfinite(img.grad).all()
    assert txt_en.grad is not None and torch.isfinite(txt_en.grad).all()
    assert txt_bn_poison.grad is None


def test_fairclip_repro_config_matches_adr005() -> None:
    cfg = load_config("configs/baselines/fairclip_repro.yaml")
    s3 = cfg["stage3"]
    assert s3["method"] == "fairclip_repro"
    assert s3["loss"]["fairclip_attribute"] == "race"
    assert s3["loss"]["lambda_cl"] == 0.0
    assert s3["training"]["optimizer"] == "adam"
    assert s3["training"]["lr"] == 1e-5
    assert s3["training"]["batch_size"] == 32
    assert s3["training"]["epochs"] == 10
    assert s3["prompts"]["en"]["negative"] == "A photo of non-glaucoma"
    assert s3["prompts"]["en"]["positive"] == "A photo of glaucoma"


def test_fairclip_repro_end_to_end_trainer_smoke(tmp_path) -> None:
    """Smoke-test fairclip_repro through full train_stage3 loop (no BN notes required)."""
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
    from fair_bangla_vlm.training.trainer import train_stage3

    class _MiniDataset(Dataset):
        def __len__(self) -> int:
            return 16

        def __getitem__(self, idx: int) -> dict:
            return {
                "patient_id": f"p{idx}",
                "pixel_values": torch.randn(3, 16, 16),
                "note_en": "glaucoma optic disc cupping" if idx % 2 else "normal healthy eye",
                "note_bn": "",  # intentionally blank -> must never be touched by fairclip_repro
                "label": idx % 2,
                "race": ["asian", "black", "white"][idx % 3],
                "gender": ["female", "male"][idx % 2],
                "ethnicity": "non-hispanic",
                "language": "english",
            }

    class _TinyCLIP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.vision_model = nn.Linear(3 * 16 * 16, 8)
            self.model.text_model = nn.Linear(8, 8)
            self.model.logit_scale = nn.Parameter(torch.tensor(2.0))
            self.embed_dim = 8

        def encode_image(self, x: torch.Tensor, normalize: bool = True) -> torch.Tensor:
            out = self.model.vision_model(x.flatten(1))
            return F.normalize(out, dim=-1) if normalize else out

        def encode_text(self, texts: list[str], device: torch.device, normalize: bool = True) -> torch.Tensor:
            vecs = []
            for t in texts:
                v = torch.zeros(8, device=device)
                v[0] = 1.0 if "glaucoma" in t and "non-" not in t else -1.0
                v[1] = len(t) / 50.0
                vecs.append(v)
            out = self.model.text_model(torch.stack(vecs, dim=0))
            return F.normalize(out, dim=-1) if normalize else out

        def get_logit_scale(self) -> torch.Tensor:
            return self.model.logit_scale.exp().clamp(max=100.0)

    loader = DataLoader(_MiniDataset(), batch_size=8, shuffle=False)
    model = _TinyCLIP()
    obj = Stage3Objective(method="fairclip_repro", lambda_ot=0.05, lambda_cl=0.0, fairclip_attribute="race")
    prompts = {
        "en": {"negative": "A photo of non-glaucoma", "positive": "A photo of glaucoma"},
        "bn": {"negative": "A photo of non-glaucoma", "positive": "A photo of glaucoma"},
    }
    res = train_stage3(
        model=model,
        objective=obj,
        train_loader=loader,
        val_loader=loader,
        test_loader=loader,
        prompts=prompts,
        cfg_train={"epochs": 1, "lr": 1e-3, "optimizer": "adam", "adam_betas": [0.1, 0.1], "adam_eps": 1e-6},
        ot_attributes=["race"],
        method="fairclip_repro",
        device=torch.device("cpu"),
        precision="fp32",
        run_dir=tmp_path / "fairclip_smoke",
        seed=42,
        n_bootstrap=10,
    )
    assert res["protocol"] == "p1_image_prompt"
    assert res["notes_used_at_test"] is False
    assert (tmp_path / "fairclip_smoke" / "test_scores.csv").exists()
    assert (tmp_path / "fairclip_smoke" / "results.json").exists()
