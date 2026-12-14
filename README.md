# MoE destination-overlap analysis

From real per-token MoE routing traces, measure, for tokens that sit on the same
source GPU before expert-parallel dispatch:

1. how many tokens have the **same set of destination GPUs**, and
2. how many overlap on **all destinations except one**,

for 8, 16, 32, 64 and 128 GPUs.

**Status: set up, not measured.** The pilot data is downloaded and validated, and
the pipeline has been smoke-tested on it. No measurement has been run yet.

## Data

[`core12345/MoE_expert_selection_trace`](https://huggingface.co/datasets/core12345/MoE_expert_selection_trace),
released with *Patterns behind Chaos* ([arXiv 2510.05497](https://arxiv.org/abs/2510.05497)).
One JSON file per request: the experts chosen at every MoE layer for every
prompt token (prefill) and for up to 128 generated tokens. 118,009 requests,
199 GB, prompts from MMLU (English and Chinese), Chinese-SimpleQA,
LiveCodeBench, HellaSwag and HuggingFaceH4.

| model key | checkpoint | routed experts | top-k | MoE layers |
|---|---|---|---|---|
| `deepseek-r1` | DeepSeek-R1, 4-bit AWQ | 256 | 8 | 58 of 61 |
| `qwen3-235b` | Qwen3-235B-A22B, FP8 | 128 | 8 | 94 of 94 |
| `kimi-k2` | Kimi-K2-Thinking | 384 | 8 | 60 of 61 |
| `llama4-maverick` | Llama-4-Maverick-17B-128E-Instruct | 128 | 1 | 24 of 48 |

Expert counts, top-k and layer counts come from the checkpoints' configs.
`inspect` confirmed them on all 920 pilot files. DeepSeek-R1, Kimi-K2 and
Llama-4 also have one shared expert each; it is not in the traces.

The traces contain expert ids only: **no expert-to-GPU placement and no record
of which tokens shared a GPU.** Both are modelled (below). Llama-4 routes each
token to one expert, so "all but one" is degenerate there.

### What the pilot showed about the data

* **Prompts are short.**
  * Median recorded prompt length:
    * MMLU and Chinese-SimpleQA: about 12–20 tokens
    * LiveCodeBench and HuggingFaceH4: about 80–110 tokens
    * HellaSwag: about 220 tokens
  * The maximum is about 500 tokens.
  * A model's pilot has about 13k prompt tokens (Llama-4: 22k), i.e. only 3–5 prefill groups of 4096 tokens.
* **Generation is capped at 128 tokens**, and almost every request reaches the cap.
  Decode groups are plentiful: about 400–460 groups of 64 tokens per model in the pilot.
* **Some prompts look truncated.** About a quarter of MMLU prompts are recorded
  with ≤10 tokens and 8% with ≤5. The recorded prefill may exclude prompt tokens
  the serving engine did not recompute (e.g. a cached prefix). Unconfirmed.
* **12 of 230 DeepSeek-R1 pilot files end with an incomplete decode step** (some
  layers missing). The parser drops that step and `inspect` reports it.

### Access

The data files are gated (approval is automatic):

1. With your Hugging Face account, open the dataset page and accept the terms.
2. Provide a read token of that account. In the cloud environment it is stored
   as a network secret for `huggingface.co` and the proxy adds it to requests.
   Elsewhere, `export HF_TOKEN=...`.

The file listing is public, so `listing` and `manifest` work without access.

## Representative subset

`manifests/subset_v1.csv` (committed): **3,320 request files, 6.7 GB (3.4% of
the dataset)**; the pilot is 920 files, 1.9 GB.

* Within a benchmark, every model gets the **same questions** (file paths line
  up across models), so model differences are not prompt differences.
* 200 questions per benchmark (all 30 for HuggingFaceH4). MMLU is spread over
  all 57 subjects (3–4 each). Chinese MMLU has only 8 subjects common to all
  four models.
* The pilot is the first 50 questions per benchmark of the same seeded order.

Regenerate with `python -m moe_overlap listing && python -m moe_overlap manifest`.

## Modelling choices

Set in `configs/experiment.toml`.

* **Placement**: contiguous blocks, expert `e` on GPU `e // (n_experts / n_gpus)`.
  This is the default in SGLang and Qwen and the "Default" placement in the
  paper's 8xH100 experiment. GPU counts: **8, 16, 32, 64, 128**. All four expert
  counts divide by 128, so at 128 GPUs each GPU hosts:
  * Qwen3 and Llama-4: 1 expert
  * DeepSeek-R1: 2 experts
  * Kimi-K2: 3 experts
* **The source GPU is left out** of every destination set: a token's local
  experts need no transfer. Tokens with all experts local have an empty set.
  They are counted in `empty` and left out of all other counts.
* **Tokens on one source GPU**. The number per GPU is a setting, not something
  in the data. It is the same for every group of a setting: partial groups are
  dropped.
  * prefill: prompts concatenated in manifest order and cut into chunks of
    `tokens_per_gpu` (default 4096), like chunked prefill; the paper fills
    batches the same way.
  * decode: continuous batching with `batch_size` concurrent requests (default
    64); a finished request's slot takes the next request.
  * Default values are placeholders. With 4096 tokens the subset yields few
    prefill groups (see above).

## Metrics

For two tokens on the same source GPU (same group, same MoE layer) with
destination sets A and B:

    extras(A, B) = |A ∪ B| - |A ∩ B|

* **identical**: extras = 0
* **one extra** (overlap on all destinations except one): extras = 1, i.e. one
  set is the other plus one GPU. Sets of equal size that differ in one GPU have
  extras = 2 and are not counted.

The output has one row per model, benchmark, phase, setting, GPU count and
layer. It holds additive counts:

* `tok_identical`, `tok_one_extra`, `tok_within_one`: tokens with at least one partner at 0 / exactly 1 / at most 1 extras
* `pairs_identical`, `pairs_one_extra` and `pairs`: unordered token pairs
* `tokens`, `empty`, `distinct_sets`, `dest_sum`, `groups`

Sum the rows over any dimension, then take ratios. The counts are exact. They
come from hashing sets and their "minus one GPU" variants, not from comparing
all pairs. Tests check them against a brute-force reference.

## Usage

```bash
pip install -r requirements.txt
python -m moe_overlap download --pilot-only   # needs dataset access
python -m moe_overlap inspect --pilot-only    # checks the traces against the model specs
python -m moe_overlap run --config configs/smoke.toml --pilot-only --limit 10 --out results/smoke.csv  # smoke test
python -m moe_overlap run --pilot-only        # pilot measurement -> results/overlap_counts.csv
python -m pytest -q
```

On this 4-CPU container, one group-layer takes:
* at 8–64 GPUs: about 1 ms for 4096 prefill tokens and 0.1 ms for 64 decode tokens
* at 128 GPUs: 27 ms / 0.6 ms, because the sets no longer fit in one 64-bit word

So the pilot takes a few minutes, and the full subset is about 4× that.

## Layout

* `moe_overlap/hf.py`: dataset listing and downloads
* `moe_overlap/manifest.py`: stratified subset
* `moe_overlap/traces.py`: request JSON → per-layer arrays, checked against the model specs
* `moe_overlap/models.py`: model specs
* `moe_overlap/placement.py`: expert → GPU
* `moe_overlap/grouping.py`: tokens per source GPU (prefill chunks, decode batches)
* `moe_overlap/overlap.py`: destination sets and overlap counts
* `moe_overlap/run.py`: experiment grid → CSV
* `configs/experiment.toml`: measurement grid; `configs/smoke.toml`: small groups for smoke tests
* `tests/`: unit tests incl. brute-force cross-check
