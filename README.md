# MoE destination-overlap analysis

From real per-token MoE routing traces, measure, for tokens that sit on the same
source GPU before expert-parallel dispatch:

1. how many tokens have the **same set of destination GPUs**, and
2. how many share **all destinations except one**,

as a function of the number of GPUs the experts are spread over.

**Status: set up, not measured.** The pipeline, subset and tests are in place.
Downloading needs access to the gated dataset (see Access). No measurement has
been run yet.

## Data

[`core12345/MoE_expert_selection_trace`](https://huggingface.co/datasets/core12345/MoE_expert_selection_trace),
released with *Patterns behind Chaos* ([arXiv 2510.05497](https://arxiv.org/abs/2510.05497)).
One JSON file per request: the experts chosen at every MoE layer for every
prompt token (prefill) and for up to 128 generated tokens. 118,009 requests,
199 GB, prompts from MMLU (English and Chinese), Chinese-SimpleQA,
LiveCodeBench, HellaSwag and HuggingFaceH4.

| model key | checkpoint | routed experts | top-k |
|---|---|---|---|
| `deepseek-r1` | DeepSeek-R1, 4-bit AWQ | 256 | 8 |
| `qwen3-235b` | Qwen3-235B-A22B, FP8 | 128 | 8 |
| `kimi-k2` | Kimi-K2-Thinking | 384 | 8 |
| `llama4-maverick` | Llama-4-Maverick-17B-128E-Instruct | 128 | 1 |

The traces contain expert ids only: **no expert-to-GPU placement and no record
of which tokens shared a GPU.** Both are modelled (below). Llama-4 routes each
token to one expert, so "all but one" is degenerate there.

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

To be agreed before the real measurement; set in `configs/experiment.toml`.

* **Placement**: contiguous blocks, expert `e` on GPU `e // (n_experts / n_gpus)`.
  This is the default in SGLang and Qwen and the "Default" placement in the
  paper's 8xH100 experiment. GPU counts: 8, 16, 32, 64 (a count is skipped when
  it does not divide the model's expert count).
* **Tokens on one source GPU**
  * prefill: prompts concatenated in manifest order and cut into chunks of
    `tokens_per_gpu` (default 4096), like chunked prefill; the paper fills
    batches the same way.
  * decode: continuous batching with `batch_size` concurrent requests (default
    64); a finished request's slot takes the next request; only full
    iterations count.
* **Source GPU**: counted with and without the source GPU in the destination
  set (`exclude_source`), i.e. all destinations vs. network destinations only.
* Shared experts are not in the traces and are assumed replicated (no dispatch).

## Metrics

For each group of tokens on one source GPU, at each MoE layer, two tokens with
destination sets A and B are:

* **identical**: `A == B`
* **one_extra**: the sets differ by one destination (`|A ^ B| == 1`)
* **one_swap**: equal size ≥ 2, sharing all but one destination each
  (`|A| == |B| >= 2`, `|A & B| == |A| - 1`)

"Overlap on all destinations except one" = one_extra or one_swap.

The output has one row per model, benchmark, phase, setting, GPU count,
`exclude_source` and layer. It holds additive counts:

* `tok_identical`, `tok_one_extra`, `tok_one_swap`, `tok_any`: tokens with at least one such partner in their group
* `pairs_identical`, `pairs_one_extra`, `pairs_one_swap` and `pairs`: unordered token pairs
* `tokens`, `distinct_sets`, `dest_sum`, `empty`, `groups`

Sum the rows over any dimension, then take ratios. The counts are exact. They
come from hashing sets and their "minus one destination" variants, not from
comparing all pairs. Tests check them against a brute-force reference.

## Usage

```bash
pip install -r requirements.txt
python -m moe_overlap download --pilot-only   # needs dataset access
python -m moe_overlap inspect --pilot-only    # checks the traces against the model specs
python -m moe_overlap run --pilot-only --limit 2 --out results/smoke.csv   # smoke test
python -m moe_overlap run --pilot-only        # pilot measurement -> results/overlap_counts.csv
python -m pytest -q
```

## Layout

* `moe_overlap/hf.py`: dataset listing and downloads
* `moe_overlap/manifest.py`: stratified subset
* `moe_overlap/traces.py`: request JSON → per-layer arrays, checked against the model specs
* `moe_overlap/models.py`: model specs
* `moe_overlap/placement.py`: expert → GPU
* `moe_overlap/grouping.py`: tokens per source GPU (prefill chunks, decode batches)
* `moe_overlap/overlap.py`: destination sets and overlap counts
* `moe_overlap/run.py`: experiment grid → CSV
* `configs/experiment.toml`: grid (models, GPU counts, batching)
* `tests/`: unit tests incl. brute-force cross-check
