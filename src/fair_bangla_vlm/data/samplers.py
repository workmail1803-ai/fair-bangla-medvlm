"""Group-stratified batch sampler guaranteeing minimum subgroup counts per OT mini-batch (P1-T05)."""

from __future__ import annotations

import math
from typing import Iterator, Sequence

import numpy as np
from torch.utils.data import Sampler


class GroupStratifiedBatchSampler(Sampler[list[int]]):
    """Yields fixed-size batches where every eligible demographic group appears at least `min_per_group` times.

    Addresses the minority-group sparsity issue (e.g., Asian patients ≈ 8% of Harvard-FairVLMed,
    which would otherwise yield only 0–2 samples in a standard random batch of 32 and starve Sinkhorn OT).
    """

    def __init__(
        self,
        group_labels: Sequence[str],
        batch_size: int,
        min_per_group: int = 4,
        seed: int = 42,
        exclude_values: tuple[str, ...] = ("unknown", "nan", ""),
    ) -> None:
        self.labels = [str(g).strip() for g in group_labels]
        self.n_samples = len(self.labels)
        self.batch_size = int(batch_size)
        self.min_per_group = int(min_per_group)
        self.seed = int(seed)
        self._epoch = 0

        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}.")
        if self.min_per_group <= 0:
            raise ValueError(f"min_per_group must be positive, got {self.min_per_group}.")

        excluded_low = {v.lower() for v in exclude_values}
        group_to_indices: dict[str, list[int]] = {}
        for idx, g in enumerate(self.labels):
            if g.lower() in excluded_low:
                continue
            group_to_indices.setdefault(g, []).append(idx)

        if not group_to_indices:
            raise ValueError("No eligible demographic groups found for GroupStratifiedBatchSampler.")

        self.group_indices: dict[str, np.ndarray] = {
            g: np.asarray(idxs, dtype=np.int64) for g, idxs in sorted(group_to_indices.items())
        }
        self.groups = list(self.group_indices.keys())

        required_slots = self.min_per_group * len(self.groups)
        if required_slots > self.batch_size:
            raise ValueError(
                f"Cannot guarantee min_per_group={self.min_per_group} across {len(self.groups)} groups "
                f"({required_slots} slots) in batch_size={self.batch_size}."
            )

        self.n_batches = max(1, math.ceil(self.n_samples / self.batch_size))

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return self.n_batches

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed + self._epoch)
        self._epoch += 1

        # Infinite cyclic shuffled cursors per group so small minority groups wrap cleanly
        group_pools: dict[str, list[int]] = {}
        for g, idxs in self.group_indices.items():
            perm = rng.permutation(idxs).tolist()
            group_pools[g] = perm

        all_pool = rng.permutation(self.n_samples).tolist()

        def _draw_from_group(g: str, k: int) -> list[int]:
            picked: list[int] = []
            while len(picked) < k:
                if not group_pools[g]:
                    group_pools[g] = rng.permutation(self.group_indices[g]).tolist()
                picked.append(group_pools[g].pop())
            return picked

        def _draw_any(k: int, exclude: set[int]) -> list[int]:
            picked: list[int] = []
            guard = 0
            while len(picked) < k:
                if not all_pool:
                    all_pool.extend(rng.permutation(self.n_samples).tolist())
                cand = all_pool.pop()
                if cand not in exclude or guard > self.n_samples:
                    picked.append(cand)
                    exclude.add(cand)
                guard += 1
            return picked

        for _ in range(self.n_batches):
            batch: list[int] = []
            for g in self.groups:
                batch.extend(_draw_from_group(g, self.min_per_group))
            remaining = self.batch_size - len(batch)
            if remaining > 0:
                batch.extend(_draw_any(remaining, set(batch)))
            rng.shuffle(batch)
            yield batch
