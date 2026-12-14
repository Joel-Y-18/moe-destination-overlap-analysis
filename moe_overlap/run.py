"""Experiment driver: per-layer overlap counts over a grid of settings.

For every model and benchmark in the manifest, every GPU count that divides
the model's expert count, both prefill and decode co-location settings, and
with/without the source GPU in the destination sets, it writes one CSV row per
MoE layer with additive OverlapCounts (sum rows, then take ratios).
"""

from __future__ import annotations

import csv
import sys
import time
import tomllib
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from . import grouping, manifest, models, overlap, placement, traces


@dataclass
class Config:
    manifest: Path
    data_dir: Path
    cache_dir: Path
    models: list[str]
    n_gpus: list[int]
    exclude_source: list[bool] = field(default_factory=lambda: [False])
    prefill_tokens_per_gpu: list[int] = field(default_factory=list)
    decode_batch_size: list[int] = field(default_factory=list)

    @classmethod
    def load(cls, path: Path, root: Path) -> "Config":
        with open(path, "rb") as f:
            raw = tomllib.load(f)
        d, g = raw["data"], raw["grid"]
        return cls(
            manifest=root / d["manifest"], data_dir=root / d["data_dir"], cache_dir=root / d["cache_dir"],
            models=list(g["models"]), n_gpus=list(g["n_gpus"]), exclude_source=list(g.get("exclude_source", [False])),
            prefill_tokens_per_gpu=list(raw.get("prefill", {}).get("tokens_per_gpu", [])),
            decode_batch_size=list(raw.get("decode", {}).get("batch_size", [])),
        )


COLUMNS = ["model", "benchmark", "phase", "group_param", "n_gpus", "exclude_source", "layer",
           *[f.name for f in overlap.OverlapCounts.__dataclass_fields__.values()]]


def load_requests(cfg: Config, rows: list[manifest.Row]) -> list[traces.RequestTrace]:
    out = []
    for r in rows:
        path = cfg.data_dir / r.path
        if not path.exists():
            print(f"  missing (not downloaded): {r.path}", file=sys.stderr)
            continue
        out.append(traces.load(path, cfg.cache_dir, rel=r.path))
    return out


def run(cfg: Config, out_csv: Path, pilot_only: bool = False, limit: int | None = None) -> int:
    rows = manifest.read(cfg.manifest, pilot_only=pilot_only, models=cfg.models)
    by_stratum: dict[tuple[str, str], list[manifest.Row]] = defaultdict(list)
    for r in sorted(rows, key=lambda r: (r.model, r.benchmark, r.rank)):
        by_stratum[(r.model, r.benchmark)].append(r)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        for (model_key, benchmark), stratum in by_stratum.items():
            spec = models.get(model_key)
            if limit:
                stratum = stratum[:limit]
            t0 = time.time()
            reqs = load_requests(cfg, stratum)
            if not reqs:
                continue
            layers = reqs[0].moe_layers
            settings = [("prefill", p) for p in cfg.prefill_tokens_per_gpu] + [("decode", b) for b in cfg.decode_batch_size]
            for n_gpus in placement.valid_gpu_counts(spec.n_experts, cfg.n_gpus):
                e2g = placement.contiguous(spec.n_experts, n_gpus)
                for excl in cfg.exclude_source:
                    for phase, param in settings:
                        groups = (grouping.prefill_groups(reqs, param, n_gpus) if phase == "prefill"
                                  else grouping.decode_groups(reqs, param, n_gpus))
                        acc = [overlap.OverlapCounts() for _ in layers]
                        for grp in groups:
                            src = grp.source_gpu if excl else None
                            for li in range(len(layers)):
                                acc[li] = acc[li] + overlap.group_counts(
                                    overlap.dest_bitsets(grp.experts[li], e2g, n_gpus, src))
                        for li, counts in enumerate(acc):
                            if counts.groups:
                                writer.writerow([model_key, benchmark, phase, param, n_gpus, excl, int(layers[li]),
                                                 *counts.astuple()])
                                written += 1
            print(f"  {model_key}/{benchmark}: {len(reqs)} requests in {time.time() - t0:.1f}s", file=sys.stderr)
    return written
