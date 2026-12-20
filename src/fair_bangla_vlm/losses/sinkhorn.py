"""Differentiable Sinkhorn Optimal Transport distance W_eps(P, P_g) (Eq. 2.3 & Eq. 4.1)."""

from __future__ import annotations

import torch
import torch.nn as nn

try:
    from geomloss import SamplesLoss as _GeomLossSamplesLoss
except ImportError:
    _GeomLossSamplesLoss = None


def pytorch_sinkhorn_1d(
    x: torch.Tensor,
    y: torch.Tensor,
    blur: float = 0.05,
    n_iters: int = 30,
) -> torch.Tensor:
    """Numerically stable log-domain 1D entropic Sinkhorn divergence in pure PyTorch (float32).

    Computes debiased Sinkhorn divergence S_eps(x, y) = OT_eps(x, y) - 0.5*OT_eps(x, x) - 0.5*OT_eps(y, y)
    so S_eps(x, x) == 0 and gradients remain clean even on small mini-batches.
    """
    x32 = x.float().reshape(-1, 1)
    y32 = y.float().reshape(-1, 1)
    eps = max(float(blur) ** 2, 1e-4)

    def _ot_eps(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        n, m = a.shape[0], b.shape[0]
        cost = (a - b.T).pow(2) * 0.5
        log_mu = torch.full((n,), -torch.log(torch.tensor(float(n), device=a.device)), device=a.device)
        log_nu = torch.full((m,), -torch.log(torch.tensor(float(m), device=a.device)), device=a.device)

        u = torch.zeros(n, device=a.device, dtype=torch.float32)
        v = torch.zeros(m, device=a.device, dtype=torch.float32)
        k_log = -cost / eps

        for _ in range(n_iters):
            u = eps * (log_mu - torch.logsumexp(k_log + v.unsqueeze(0) / eps, dim=1))
            v = eps * (log_nu - torch.logsumexp(k_log.T + u.unsqueeze(0) / eps, dim=1))

        log_pi = (u.unsqueeze(1) + v.unsqueeze(0) - cost) / eps
        pi = torch.exp(log_pi)
        return torch.sum(pi * cost)

    return (_ot_eps(x32, y32) - 0.5 * _ot_eps(x32, x32) - 0.5 * _ot_eps(y32, y32)).clamp(min=0.0)


class MultiAttributeSinkhornLoss(nn.Module):
    """Multi-attribute Sinkhorn OT alignment loss: sum_{g in G} W_eps(P, P_g)."""

    def __init__(
        self,
        blur: float = 0.05,
        scaling: float = 0.9,
        n_iters: int = 30,
        min_group_size: int = 2,
        prefer_geomloss: bool = True,
    ) -> None:
        super().__init__()
        self.blur = float(blur)
        self.scaling = float(scaling)
        self.n_iters = int(n_iters)
        self.min_group_size = int(min_group_size)
        self._geomloss = (
            _GeomLossSamplesLoss(loss="sinkhorn", p=2, blur=self.blur, scaling=self.scaling, backend="tensorized")
            if (prefer_geomloss and _GeomLossSamplesLoss is not None)
            else None
        )

    def distance(self, p_all: torch.Tensor, p_group: torch.Tensor) -> torch.Tensor:
        """Compute W_eps(P, P_g) strictly in float32 for numerical stability under FP16 AMP."""
        a = p_all.float().reshape(-1, 1)
        b = p_group.float().reshape(-1, 1)
        if self._geomloss is not None:
            return self._geomloss(a, b)
        return pytorch_sinkhorn_1d(a, b, blur=self.blur, n_iters=self.n_iters)

    def forward(
        self,
        scores: torch.Tensor,
        group_attributes: dict[str, list[str]],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Align overall score distribution P with each demographic & language group P_g."""
        device = scores.device
        total = torch.zeros((), device=device, dtype=torch.float32)
        per_attr_log: dict[str, float] = {}
        n_active_attrs = 0
        total_active_groups = 0

        for attr_name, values in group_attributes.items():
            unique_groups = sorted(set(values))
            if len(unique_groups) < 2:
                per_attr_log[f"active_groups_{attr_name}"] = 0.0
                continue

            attr_loss = torch.zeros((), device=device, dtype=torch.float32)
            n_groups = 0
            for g in unique_groups:
                idx = [i for i, v in enumerate(values) if v == g]
                if len(idx) < self.min_group_size or len(idx) == len(values):
                    continue
                idx_t = torch.tensor(idx, device=device, dtype=torch.long)
                attr_loss = attr_loss + self.distance(scores, scores[idx_t])
                n_groups += 1

            per_attr_log[f"active_groups_{attr_name}"] = float(n_groups)
            total_active_groups += n_groups
            if n_groups > 0:
                attr_mean = attr_loss / n_groups
                total = total + attr_mean
                per_attr_log[attr_name] = float(attr_mean.detach().item())
                n_active_attrs += 1

        per_attr_log["active_groups_total"] = float(total_active_groups)
        if n_active_attrs > 0:
            total = total / n_active_attrs
        return total, per_attr_log
