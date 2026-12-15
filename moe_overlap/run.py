"""Experiment drivers: per-layer overlap counts over a grid of settings.

* inference: core12345 serving traces (manifest); prefill chunks and decode batches
* training:  FLAME-MoE pretraining traces; chunks of whole 2,048-token sequences
* baseline:  the same settings with uniformly random routing

Every output row holds additive OverlapCounts (sum rows, then take ratios).
"""

from __future__ import annotations

import csv
import sys
import time
import tomllib
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import baseline, flame, grouping, manifest, models, overlap, placement, traces

COUNT_FIELDS = list(overlap.OverlapCounts.__dataclass_fields__)


@dataclass
class Config:
    manifest: Path
    data_dir: Path
    cache_dir: Path
    models: list[str]
    n_gpus: list[int]
    exclude_source: bool = True    # leave the source GPU out of destination sets
    group_by: str = "model"        # "model": benchmarks mixed in one request stream; "benchmark": separately
    prefill_tokens_per_gpu: list[int] = field(default_factory=list)
    decode_batch_size: list[int] = field(default_factory=list)
    flame_dir: Path | None = None
    flame_models: list[str] = field(default_factory=list)
    flame_tokens_per_gpu: list[int] = field(default_factory=list)        # every checkpoint
    flame_final_tokens_per_gpu: list[int] = field(default_factory=list)  # final checkpoint only
    flame_row_group: int = 0

    @classmethod
    def load(cls, path: Path, root: Path) -> "Config":
        with open(path, "rb") as f:
            raw = tomllib.load(f)
        d, g, t = raw["data"], raw["grid"], raw.get("training", {})
        return cls(
            manifest=root / d["manifest"], data_dir=root / d["data_dir"], cache_dir=root / d["cache_dir"],
            models=list(g["models"]), n_gpus=list(g["n_gpus"]),
            exclude_source=bool(g.get("exclude_source", True)), group_by=g.get("group_by", "model"),
            prefill_tokens_per_gpu=list(raw.get("prefill", {}).get("tokens_per_gpu", [])),
            decode_batch_size=list(raw.get("decode", {}).get("batch_size", [])),
            flame_dir=root / t["data_dir"] if "data_dir" in t else None,
            flame_models=list(t.get("models", [])),
            flame_tokens_per_gpu=list(t.get("tokens_per_gpu", [])),
            flame_final_tokens_per_gpu=list(t.get("final_tokens_per_gpu", [])),
            flame_row_group=int(t.get("row_group", 0)),
        )


def _accumulate(groups, n_layers: int, e2g: np.ndarray, n_gpus: int, exclude_source: bool):
    acc = [overlap.OverlapCounts() for _ in range(n_layers)]
    for grp in groups:
        src = grp.source_gpu if exclude_source else None
        for li in range(n_layers):
            acc[li] = acc[li] + overlap.group_counts(overlap.dest_bitsets(grp.experts[li], e2g, n_gpus, src))
    return acc


def _interleave(rows: list[manifest.Row]) -> list[manifest.Row]:
    """Mix benchmarks: rank 0 of every benchmark, then rank 1, ... (deterministic)."""
    return sorted(rows, key=lambda r: (r.rank, r.benchmark))


def run_inference(cfg: Config, out_csv: Path, pilot_only: bool = False, limit: int | None = None) -> int:
    rows = manifest.read(cfg.manifest, pilot_only=pilot_only, models=cfg.models)
    streams: dict[tuple[str, str], list[manifest.Row]] = defaultdict(list)
    for r in rows:
        streams[(r.model, "mixed" if cfg.group_by == "model" else r.benchmark)].append(r)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "benchmark", "phase", "group_param", "n_gpus", "exclude_source", "layer", *COUNT_FIELDS])
        for (model_key, bench), stream in sorted(streams.items()):
            spec = models.get(model_key)
            stream = _interleave(stream)[:limit] if limit else _interleave(stream)
            t0 = time.time()
            reqs = [traces.load(cfg.data_dir / r.path, cfg.cache_dir, rel=r.path)
                    for r in stream if (cfg.data_dir / r.path).exists()]
            if not reqs:
                continue
            layers = reqs[0].moe_layers
            settings = [("prefill", p) for p in cfg.prefill_tokens_per_gpu] + [("decode", b) for b in cfg.decode_batch_size]
            for n_gpus in placement.valid_gpu_counts(spec.n_experts, cfg.n_gpus):
                e2g = placement.contiguous(spec.n_experts, n_gpus)
                for phase, param in settings:
                    groups = (grouping.prefill_groups(reqs, param, n_gpus) if phase == "prefill"
                              else grouping.decode_groups(reqs, param, n_gpus))
                    for li, c in enumerate(_accumulate(groups, len(layers), e2g, n_gpus, cfg.exclude_source)):
                        if c.groups:
                            writer.writerow([model_key, bench, phase, param, n_gpus, cfg.exclude_source,
                                             int(layers[li]), *c.astuple()])
                            written += 1
            f.flush()
            print(f"  {model_key}/{bench}: {len(reqs)} requests in {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    return written


def run_training(cfg: Config, out_csv: Path) -> int:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "checkpoint", "final", "phase", "group_param", "n_gpus", "exclude_source", "layer",
                         *COUNT_FIELDS])
        for key in cfg.flame_models:
            spec = flame.MODELS[key]
            for it in spec.iters:
                t0 = time.time()
                experts = flame.load_checkpoint(spec, it, cfg.flame_dir, cfg.flame_row_group)  # [L, N, k]
                final = it == spec.iters[-1]
                sizes = cfg.flame_tokens_per_gpu + (cfg.flame_final_tokens_per_gpu if final else [])
                for n_gpus in placement.valid_gpu_counts(flame.N_EXPERTS, cfg.n_gpus):
                    e2g = placement.contiguous(flame.N_EXPERTS, n_gpus)
                    for tpg in sizes:
                        groups = grouping.chunk_groups(experts, tpg, n_gpus, "train")
                        for li, c in enumerate(_accumulate(groups, len(spec.layers), e2g, n_gpus, cfg.exclude_source)):
                            writer.writerow([key, it, final, "train", tpg, n_gpus, cfg.exclude_source,
                                             spec.layers[li], *c.astuple()])
                            written += 1
                f.flush()
                print(f"  {key} iter {it}: {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    return written


def run_baseline(cfg: Config, out_csv: Path, seed: int = 0) -> int:
    """Random routing for every (experts, top-k, group size, GPU count) used above."""
    shapes = {}  # label -> (n_experts, top_k, group sizes)
    for key in cfg.models:
        spec = models.get(key)
        shapes[key] = (spec.n_experts, spec.top_k, sorted(set(cfg.prefill_tokens_per_gpu + cfg.decode_batch_size)))
    if cfg.flame_models:
        shapes["flame"] = (flame.N_EXPERTS, flame.TOP_K,
                           sorted(set(cfg.flame_tokens_per_gpu + cfg.flame_final_tokens_per_gpu)))
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "n_experts", "top_k", "group_size", "n_gpus", "exclude_source", *COUNT_FIELDS])
        for label, (n_experts, top_k, sizes) in shapes.items():
            for n_gpus in placement.valid_gpu_counts(n_experts, cfg.n_gpus):
                for size in sizes:
                    n_groups = max(8, 65536 // size)  # >= 64k tokens per setting
                    c = baseline.counts(n_experts, top_k, size, n_gpus, n_groups, seed, cfg.exclude_source)
                    writer.writerow([label, n_experts, top_k, size, n_gpus, cfg.exclude_source, *c.astuple()])
                    written += 1
    return written
