import csv

import numpy as np

from moe_overlap import baseline, flame, run


def test_random_experts_are_distinct_and_in_range():
    e = baseline.random_experts(np.random.default_rng(0), 500, 64, 6)
    assert e.shape == (500, 6) and e.min() >= 0 and e.max() < 64
    assert all(len(set(row)) == 6 for row in e.tolist())


def test_training_run_on_synthetic_cache(tmp_path, monkeypatch):
    model = flame.FlameModel("flame-test", "flame-moe-test", "x", (2, 3), (10, 20))
    monkeypatch.setitem(flame.MODELS, model.key, model)
    rng = np.random.default_rng(1)
    n_tokens = 8192
    for it in model.iters:
        for layer in model.layers:
            p = flame.cache_path(tmp_path, model, it, layer, 0)
            p.parent.mkdir(parents=True, exist_ok=True)
            np.save(p, baseline.random_experts(rng, n_tokens, 64, 6).astype(np.uint8))
    cfg = run.Config(manifest=tmp_path, data_dir=tmp_path, cache_dir=tmp_path, models=[], n_gpus=[8, 64, 128],
                     flame_dir=tmp_path, flame_models=[model.key], flame_tokens_per_gpu=[2048],
                     flame_final_tokens_per_gpu=[4096])
    out = tmp_path / "train.csv"
    n = run.run_training(cfg, out)
    rows = list(csv.DictReader(open(out)))
    assert n == len(rows)
    assert {r["n_gpus"] for r in rows} == {"8", "64"}  # 128 GPUs cannot hold 64 experts
    # every checkpoint at 2048 tokens; the final one also at 4096
    assert {(r["checkpoint"], r["group_param"]) for r in rows} == {("10", "2048"), ("20", "2048"), ("20", "4096")}
    for r in rows:
        assert int(r["tokens"]) + int(r["empty"]) == n_tokens  # all tokens of the slice, once per layer


def test_baseline_counts_shrink_with_more_gpus():
    few = baseline.counts(64, 6, 2048, 8, n_groups=4)
    many = baseline.counts(64, 6, 2048, 64, n_groups=4)
    assert few.tok_identical / few.tokens > many.tok_identical / many.tokens
