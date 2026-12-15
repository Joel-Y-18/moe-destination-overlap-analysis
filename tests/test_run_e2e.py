"""End-to-end run of the driver on synthetic request files in the dataset card's format."""

import csv
import json
from collections import defaultdict

import numpy as np

from moe_overlap import manifest, run


def write_request(path, rng, prompt_tokens, gen_tokens, n_experts=128, k=8, layers=(1, 2, 3)):
    def pick(n):
        return [sorted(rng.choice(n_experts, size=k, replace=False).tolist()) for _ in range(n)]
    elems = [{"0": None, **{str(l): pick(prompt_tokens) for l in layers}}]
    for _ in range(gen_tokens):
        elems.append({"0": None, **{str(l): pick(1) for l in layers}})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(elems))


def test_run_grid_on_synthetic_traces(tmp_path):
    rng = np.random.default_rng(0)
    data = tmp_path / "data"
    rows, prompt_total, gens = [], 0, []
    for i in range(6):
        rel = f"Qwen/Qwen3-235B-A22B-FP8/mmlu/anatomy/{i}.json"
        t, d = int(rng.integers(20, 60)), int(rng.integers(0, 12))
        write_request(data / rel, rng, t, d)
        prompt_total += t
        gens.append(d)
        rows.append(manifest.Row("qwen3-235b", "mmlu", "anatomy", f"{i}.json", rel, (data / rel).stat().st_size, i, True))
    manifest.write(rows, tmp_path / "subset.csv")
    (tmp_path / "exp.toml").write_text(f"""
[data]
manifest = "{tmp_path / 'subset.csv'}"
data_dir = "{data}"
cache_dir = "{tmp_path / 'cache'}"
[grid]
models = ["qwen3-235b"]
n_gpus = [8, 64, 128, 100]
exclude_source = true
[prefill]
tokens_per_gpu = [32]
[decode]
batch_size = [2]
""")
    cfg = run.Config.load(tmp_path / "exp.toml", tmp_path)
    cfg.group_by = "benchmark"
    out = tmp_path / "out.csv"
    n_rows = run.run_inference(cfg, out)
    got = list(csv.DictReader(open(out)))
    assert len(got) == n_rows > 0
    assert {r["n_gpus"] for r in got} == {"8", "64", "128"}      # 100 does not divide 128 experts
    assert {r["layer"] for r in got} == {"1", "2", "3"}
    assert {r["exclude_source"] for r in got} == {"True"}

    per = defaultdict(lambda: defaultdict(int))
    for r in got:
        key = (r["phase"], r["n_gpus"])
        for f in ("tokens", "empty", "tok_within_one", "tok_identical", "tok_one_extra", "pairs", "groups"):
            per[key][f] += int(r[f])
    def full_decode_iterations(gen_lengths, slots):
        queue = [d for d in gen_lengths if d > 0]
        active, queue = queue[:slots], queue[slots:]
        iterations = 0
        while len(active) == slots:
            iterations += 1
            active = [r - 1 if r > 1 else queue.pop(0) for r in active if r > 1 or queue]
        return iterations

    for (phase, g), s in per.items():
        per_layer = (prompt_total // 32) * 32 if phase == "prefill" else full_decode_iterations(gens, 2) * 2
        assert s["tokens"] + s["empty"] == per_layer * 3   # every token counted once per layer
        assert max(s["tok_identical"], s["tok_one_extra"]) <= s["tok_within_one"] <= s["tokens"]
