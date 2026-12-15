"""Random-routing reference: the same counts when every token picks its top-k
experts uniformly at random (distinct, independent across tokens). Shows how
much overlap the group size and GPU count produce by chance alone."""

from __future__ import annotations

import numpy as np

from . import overlap, placement


def random_experts(rng: np.random.Generator, n_tokens: int, n_experts: int, top_k: int) -> np.ndarray:
    return np.argpartition(rng.random((n_tokens, n_experts)), top_k - 1, axis=1)[:, :top_k]


def counts(n_experts: int, top_k: int, group_size: int, n_gpus: int, n_groups: int,
           seed: int = 0, exclude_source: bool = True) -> overlap.OverlapCounts:
    rng = np.random.default_rng(seed)
    e2g = placement.contiguous(n_experts, n_gpus)
    acc = overlap.OverlapCounts()
    for g in range(n_groups):
        experts = random_experts(rng, group_size, n_experts, top_k)
        acc = acc + overlap.group_counts(
            overlap.dest_bitsets(experts, e2g, n_gpus, g % n_gpus if exclude_source else None))
    return acc
