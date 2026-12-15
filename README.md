# MoE destination-overlap analysis

From real per-token MoE routing traces, measure, for tokens that sit on the same
source GPU before expert-parallel dispatch:

1. how many tokens have the **same set of destination GPUs** as another token, and
   how many are within a **tolerance T** of another token's set
   (`|A ∪ B| - |A ∩ B| <= T`; T = 0 and 2);
2. when every token is multicast along a **Steiner tree on an expander** (degree 4
   or 8), how large the **batches** of tokens sharing an outgoing link of the source
   are, with a whole-batch tolerance T = 0, 2, 4 on the destinations below that link;

for 8 to 128 GPUs, in inference (serving) and training.

**Report: [`report/report.pdf`](report/report.pdf)** (5 pages). In short:

* At 8 GPUs nearly every token has an identical partner, under real and random
  routing alike, so that regime says little about routing.
* From 32 GPUs on, real routing overlaps far more than chance. At 64 GPUs with
  4,096 tokens per GPU:
  * inference prefill: 5–16% of tokens have an identical partner, 16–57% one
    within T = 2
  * training: 15–23% identical, 60–73% within T = 2
  * random routing: 0% identical, 0–2% within T = 2
* Overlap scales with the number of tokens per GPU and grows during pretraining.
* Multicast batching on expanders: at T = 0, from 32 GPUs on, 79–96% of
  per-link batches hold a single token (top-8 models). At 64 GPUs on degree-8
  expanders, DeepSeek-R1 prefill batches average 2.2 tokens at T = 0 and 4.2 at
  T = 4. Degree 8 batches more than degree 4, and the three random graphs per
  size and degree agree within 9% from 32 GPUs on.

Per-layer counts and summaries are in [`results/`](results/).

## Data

**Inference:** [`core12345/MoE_expert_selection_trace`](https://huggingface.co/datasets/core12345/MoE_expert_selection_trace),
released with *Patterns behind Chaos* ([arXiv 2510.05497](https://arxiv.org/abs/2510.05497)).
One JSON file per request: the experts chosen at every MoE layer for every
prompt token (prefill) and for up to 128 generated tokens. 118,009 requests,
199 GB, prompts from MMLU (English and Chinese), Chinese-SimpleQA,
LiveCodeBench, HellaSwag and HuggingFaceH4. The files are gated (approval is
automatic): accept the terms on the dataset page, then provide a read token.
In the cloud environment it is a network secret for `huggingface.co`;
elsewhere, `export HF_TOKEN=...`.

| model key | checkpoint | routed experts | top-k | MoE layers |
|---|---|---|---|---|
| `deepseek-r1` | DeepSeek-R1, 4-bit AWQ | 256 | 8 | 58 of 61 |
| `qwen3-235b` | Qwen3-235B-A22B, FP8 | 128 | 8 | 94 of 94 |
| `kimi-k2` | Kimi-K2-Thinking | 384 | 8 | 60 of 61 |
| `llama4-maverick` | Llama-4-Maverick-17B-128E-Instruct | 128 | 1 | 24 of 48 |

Subset (`manifests/subset_v1.csv`):
* 3,320 requests (6.7 GB, 3.4% of the dataset), i.e. 830 per model.
* Within each benchmark, every model gets the same questions.
* MMLU is spread over its 57 subjects.
* Regenerate with `python -m moe_overlap listing && python -m moe_overlap manifest`.

**Training:** [`CMU-FLAME/FLAME-MoE-Traces`](https://huggingface.co/datasets/CMU-FLAME/FLAME-MoE-Traces),
from FLAME-MoE ([arXiv 2505.20225](https://arxiv.org/abs/2505.20225)).
* Models: 290M, 721M and 1.7B active parameters, each with 64 routed experts
  (top-6) plus 2 shared experts.
* Checkpoints: 11 per model.
* Every checkpoint routes the same 52M-token stream of 2,048-token sequences.
* We read one 1,048,576-token block (512 sequences) per checkpoint and layer,
  expert ids only, about 5 MB each.
* The files are public.

Pilot findings about the inference data:
* Prompts are short: median 12–110 tokens, maximum about 500.
* About a quarter of MMLU prompts are recorded with ≤10 tokens, so some may be truncated.
* A few DeepSeek-R1 files end with an incomplete decode step; the parser drops it.
* FLAME 1.7B checkpoint 3300 has collapsed routing in every layer (an outlier).

## Modelling choices

Set in `configs/experiment.toml`. The traces contain expert ids only, so
placement and co-location are modelled.

* **Placement**: contiguous blocks, expert `e` on GPU `e // (n_experts / n_gpus)`,
  for 8, 16, 32, 64 and 128 GPUs. FLAME has only 64 experts, so it stops at 64.
* **The source GPU is left out** of every destination set. Tokens whose experts
  are all local are counted in `empty` and left out of all other counts.
* **Tokens on one source GPU**:
  * inference prefill: a model's requests from all benchmarks, interleaved,
    with prompts concatenated and cut into 4,096 tokens per GPU;
  * inference decode: continuous batching with 64 or 256 concurrent requests per GPU;
  * training: 1, 2 or 8 whole 2,048-token sequences per GPU.
* **Random-routing baseline**: the same grid with uniformly random top-k experts.

## Metrics

**Overlap of whole destination sets.** For two tokens on the same source GPU (same
group, same MoE layer) with destination sets A and B, `extras(A, B) = |A ∪ B| - |A ∩ B|`.
A token is within T if another token has extras <= T with it:

* **identical**: T = 0
* **within two**: T = 2, which includes identical sets

The result files (`results/inference_counts.csv`, `training_counts.csv`,
`baseline_counts.csv`) have one row per model, setting, GPU count and layer, with
additive counts:

* `tok_identical` and `tok_within_two`: tokens with at least one such partner in their group
* `pairs`, `pairs_identical` and `pairs_within_two`: token pairs
* `tokens`, `empty`, `distinct_sets`, `dest_sum`, `groups`

Sum the rows, then take ratios. The counts are exact: sets are hashed together
with their "minus one GPU" and "minus two GPUs" variants. Tests check them against
brute force.

**Multicast trees and per-link batching** (`python -m moe_overlap multicast`,
code in `moe_overlap/_multicast.c`, compiled with gcc on first use):

* **Network:** random regular graphs (degree 4 and 8, three seeds per GPU count),
  stored in `topologies/`. GPU i is node i.
* **Tree:** a Steiner tree per destination set, by the shortest-path heuristic.
* **Branch sets:** each outgoing link of the source used by the tree carries the
  token's branch set (its destinations below that link).
* **Batch rule:** a batch on a link is valid when `|∪ - ∩|` of its members' branch
  sets is <= T, for the batch as a whole.
* **Greedy batch merging:** identical branch sets form one batch. Batches are then
  visited from largest to smallest, and each is merged into the earlier batch whose
  merged `|∪ - ∩|` is smallest, if that is <= T.
* **Output:** `results/multicast_{inference,training}_hist.csv.gz` hold batch-size
  histograms per setting, graph and T; `results/multicast_{inference,training}_totals.csv`
  hold tokens, (token, link) uses and tree edges. The C code is checked against a
  Python reference.

## Usage

```bash
pip install -r requirements.txt
python -m moe_overlap download            # inference subset (needs dataset access)
python -m moe_overlap flame-fetch         # training-trace slices
python -m moe_overlap run                 # -> results/inference_counts.csv
python -m moe_overlap train               # -> results/training_counts.csv
python -m moe_overlap baseline            # -> results/baseline_counts.csv
python -m moe_overlap multicast --models deepseek-r1 qwen3-235b kimi-k2 llama4-maverick \
    --flame-models flame-290m flame-721m flame-1.7b   # -> results/multicast_{inference,training}_*.csv
python report/make_assets.py              # figures, tables, numbers; results/summary_*.csv
(cd report && latexmk -pdf report.tex)    # report/report.pdf
python -m pytest -q
```

On this 4-CPU container, `run` took about 11 minutes and `train` about 14; `baseline` is quicker.

* `inspect --pilot-only` checks downloaded traces against the model specs.
* `configs/smoke.toml` runs the pipeline on a few requests.

## Layout

* `moe_overlap/hf.py`: inference dataset listing and downloads
* `moe_overlap/flame.py`: training traces (partial parquet reads)
* `moe_overlap/manifest.py`: stratified subset
* `moe_overlap/traces.py`: request JSON → per-layer arrays, checked against the model specs
* `moe_overlap/models.py`: model specs
* `moe_overlap/placement.py`: expert → GPU
* `moe_overlap/grouping.py`: tokens per source GPU
* `moe_overlap/overlap.py`: destination sets and exact overlap counts
* `moe_overlap/baseline.py`: random-routing reference
* `moe_overlap/topology.py`: expander graphs and shortest-path tables
* `moe_overlap/multicast.py`, `moe_overlap/_multicast.c`: Steiner trees and per-link batching
* `moe_overlap/run.py`: experiment drivers → CSV
* `configs/`: experiment and smoke-test grids
* `report/`: LaTeX report and its asset generator (figures and tables are generated, not hand-edited)
* `results/`: per-layer counts and summaries
* `tests/`: unit tests incl. brute-force cross-check
