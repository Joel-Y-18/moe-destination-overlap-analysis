"""Model specifications for the traces in core12345/MoE_expert_selection_trace.

``n_experts`` and ``top_k`` come from each model's published architecture.
``python -m moe_overlap inspect`` checks them against the downloaded traces
(row length == top_k, every expert id < n_experts).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    key: str           # short name used in configs and outputs
    hf_dir: str        # top-level folder of the model inside the dataset
    n_experts: int     # routed experts per MoE layer (shared experts are not in the traces)
    top_k: int         # routed experts selected per token
    n_moe_layers: int  # layers with routing (dense layers are null in the traces)
    note: str = ""


# Values from each checkpoint's config.json on Hugging Face (Llama-4's config is
# gated; its values come from the model name, the paper and the traces).
MODELS: dict[str, ModelSpec] = {
    spec.key: spec
    for spec in [
        ModelSpec(
            "deepseek-r1", "cognitivecomputations/DeepSeek-R1-AWQ", 256, 8, 58,
            "4-bit AWQ; 61 layers, first 3 dense; 1 shared expert; routing limited to 4 of 8 expert groups",
        ),
        ModelSpec("qwen3-235b", "Qwen/Qwen3-235B-A22B-FP8", 128, 8, 94, "FP8; all 94 layers MoE; no shared expert"),
        ModelSpec("kimi-k2", "moonshotai/Kimi-K2-Thinking", 384, 8, 60,
                  "61 layers, first dense; 1 shared expert; no group limit"),
        ModelSpec(
            "llama4-maverick", "meta-llama/Llama-4-Maverick-17B-128E-Instruct", 128, 1, 24,
            "every other layer MoE; 1 shared expert; top-1, so 'all but one' is degenerate",
        ),
    ]
}

BY_HF_DIR: dict[str, ModelSpec] = {spec.hf_dir: spec for spec in MODELS.values()}


def get(key: str) -> ModelSpec:
    try:
        return MODELS[key]
    except KeyError:
        raise KeyError(f"unknown model {key!r}; known: {', '.join(MODELS)}") from None
