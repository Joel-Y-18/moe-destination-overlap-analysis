"""Model specifications for the traces in core12345/MoE_expert_selection_trace.

``n_experts`` and ``top_k`` come from each model's published architecture.
``python -m moe_overlap inspect`` checks them against the downloaded traces
(row length == top_k, every expert id < n_experts).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    key: str        # short name used in configs and outputs
    hf_dir: str     # top-level folder of the model inside the dataset
    n_experts: int  # routed experts per MoE layer (shared experts are not in the traces)
    top_k: int      # routed experts selected per token
    note: str = ""


MODELS: dict[str, ModelSpec] = {
    spec.key: spec
    for spec in [
        ModelSpec(
            "deepseek-r1",
            "cognitivecomputations/DeepSeek-R1-AWQ",
            256,
            8,
            "DeepSeek-V3 architecture, 4-bit AWQ; node-limited routing (8 groups, top-4 groups)",
        ),
        ModelSpec("qwen3-235b", "Qwen/Qwen3-235B-A22B-FP8", 128, 8, "FP8"),
        ModelSpec("kimi-k2", "moonshotai/Kimi-K2-Thinking", 384, 8, ""),
        ModelSpec(
            "llama4-maverick",
            "meta-llama/Llama-4-Maverick-17B-128E-Instruct",
            128,
            1,
            "top-1 routing: 'overlap on all but one' is degenerate",
        ),
    ]
}

BY_HF_DIR: dict[str, ModelSpec] = {spec.hf_dir: spec for spec in MODELS.values()}


def get(key: str) -> ModelSpec:
    try:
        return MODELS[key]
    except KeyError:
        raise KeyError(f"unknown model {key!r}; known: {', '.join(MODELS)}") from None
