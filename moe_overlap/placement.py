"""Expert -> GPU placement.

The traces contain expert ids only. Default placement is contiguous blocks,
expert e on GPU e // (n_experts / n_gpus). This is the default in SGLang and
Qwen, and the "Default" placement in the trace paper's 8xH100 experiment
(experts 0-15 on GPU 0, 16-31 on GPU 1, ...).
"""

from __future__ import annotations

import numpy as np


def contiguous(n_experts: int, n_gpus: int) -> np.ndarray:
    """expert_to_gpu[e] for contiguous blocks of n_experts / n_gpus experts."""
    if n_gpus <= 0 or n_experts % n_gpus:
        raise ValueError(f"{n_experts} experts cannot be split evenly over {n_gpus} GPUs")
    return (np.arange(n_experts) // (n_experts // n_gpus)).astype(np.int64)


def valid_gpu_counts(n_experts: int, candidates: list[int]) -> list[int]:
    return [g for g in candidates if 0 < g <= n_experts and n_experts % g == 0]
