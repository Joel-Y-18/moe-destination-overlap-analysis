"""Multicast trees on expanders and per-link batching of tokens (wrapper and drivers).

The work happens in _multicast.c (compiled on first use with gcc): Steiner tree per
destination set, branch set per outgoing link of the source, greedy batch merging
with whole-batch tolerance T, batch-size histograms. See that file for the rules.

Outputs (one row per setting and graph):
  *_hist.csv.gz batch-size histogram: ..., T, batch_size, n_batches
  *_totals.csv  tokens, empty, link_uses, tree_edges, destinations, batches per T
"""

from __future__ import annotations

import csv
import ctypes
import gzip
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from . import flame, grouping, manifest, models, placement, topology, traces

HERE = Path(__file__).resolve().parent
SRC = HERE / "_multicast.c"
LIB = HERE / "_build" / "libmulticast.so"
TOTALS = ["tokens", "empty", "link_uses", "tree_edges", "destinations"]
_lib_handle = None


def _lib():
    global _lib_handle
    if _lib_handle is None:
        if not LIB.exists() or LIB.stat().st_mtime < SRC.stat().st_mtime:
            LIB.parent.mkdir(exist_ok=True)
            tmp = LIB.with_name(f"libmulticast.{os.getpid()}.so")
            subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", str(tmp), str(SRC)], check=True)
            tmp.replace(LIB)
        lib = ctypes.CDLL(str(LIB))
        i16 = np.ctypeslib.ndpointer(np.int16, flags="C_CONTIGUOUS")
        i32 = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
        i64 = np.ctypeslib.ndpointer(np.int64, flags="C_CONTIGUOUS")
        c_int = ctypes.c_int
        lib.process_group.argtypes = [c_int, i16, i16, i16, c_int, c_int, c_int, c_int, c_int, i32, c_int, i32, c_int,
                                      i64, i64]
        lib.process_group.restype = c_int
        _lib_handle = lib
    return _lib_handle


def process_group(graph: topology.Graph, src: int, gpus: np.ndarray, tolerances: np.ndarray, max_size: int,
                  hist: np.ndarray, totals: np.ndarray) -> None:
    """Accumulate batch-size histograms [n_T, max_size + 1] and totals [5] for one group.

    gpus: int32 [L, n_tok, k], the GPU of every selected expert (entries equal to src are local).
    """
    L, n_tok, k = gpus.shape
    rc = _lib().process_group(graph.n, graph.dist, graph.nh, graph.adj, graph.degree, int(src), L, n_tok, k, gpus,
                              len(tolerances), tolerances, max_size, hist, totals)
    if rc != 0:
        raise MemoryError("process_group failed")


def graphs_for(n: int, degrees: list[int], seeds: list[int], topo_dir: Path) -> list[topology.Graph]:
    return [topology.expander(n, d, s, topo_dir) for d in degrees if d < n for s in seeds]


HIST_HEAD = ["dataset", "model", "phase", "group_param", "n_gpus", "degree", "seed", "T", "batch_size", "n_batches"]
TOT_HEAD = ["dataset", "model", "phase", "group_param", "n_gpus", "degree", "seed", "lambda2", "diameter", *TOTALS]


class _Writer:
    def __init__(self, prefix: Path, tolerances: list[int]):
        prefix.parent.mkdir(parents=True, exist_ok=True)
        self.tol = tolerances
        self.fh = gzip.open(f"{prefix}_hist.csv.gz", "wt", newline="")
        self.ft = open(f"{prefix}_totals.csv", "w", newline="")
        self.wh, self.wt = csv.writer(self.fh), csv.writer(self.ft)
        self.wh.writerow(HIST_HEAD)
        self.wt.writerow(TOT_HEAD + [f"batches_T{t}" for t in tolerances])

    def write(self, key: list, graph: topology.Graph, hist: np.ndarray, totals: np.ndarray) -> None:
        if totals[0] + totals[1] == 0:  # no complete group for this setting
            return
        base = key + [graph.n, graph.degree, graph.seed]
        for ti, t in enumerate(self.tol):
            for size in np.nonzero(hist[ti])[0]:
                self.wh.writerow(base + [t, int(size), int(hist[ti, size])])
        self.wt.writerow(base + [f"{graph.lambda2:.4f}", graph.diameter, *map(int, totals),
                                 *[int(hist[ti].sum()) for ti in range(len(self.tol))]])
        self.fh.flush()
        self.ft.flush()

    def close(self):
        self.fh.close()
        self.ft.close()


def _run_groups(groups_fn, graphs, tolerances, max_size, k_label, writer, key):
    tol = np.asarray(tolerances, dtype=np.int32)
    acc = {g.name: (np.zeros((len(tol), max_size + 1), dtype=np.int64), np.zeros(len(TOTALS), dtype=np.int64))
           for g in graphs}
    for grp, gpus in groups_fn():
        for g in graphs:
            process_group(g, grp.source_gpu, gpus, tol, max_size, *acc[g.name])
    for g in graphs:
        writer.write(key, g, *acc[g.name])


def run_inference(cfg, out_prefix: Path, degrees, seeds, tolerances, topo_dir: Path,
                  pilot_only: bool = False, limit: int | None = None) -> None:
    from .run import _interleave

    rows = manifest.read(cfg.manifest, pilot_only=pilot_only, models=cfg.models)
    writer = _Writer(out_prefix, tolerances)
    for model_key in cfg.models:
        spec = models.get(model_key)
        stream = _interleave([r for r in rows if r.model == model_key])
        stream = stream[:limit] if limit else stream
        reqs = [traces.load(cfg.data_dir / r.path, cfg.cache_dir, rel=r.path)
                for r in stream if (cfg.data_dir / r.path).exists()]
        if not reqs:
            continue
        settings = [("prefill", p) for p in cfg.prefill_tokens_per_gpu] + [("decode", b) for b in cfg.decode_batch_size]
        for n in placement.valid_gpu_counts(spec.n_experts, cfg.n_gpus):
            graphs = graphs_for(n, degrees, seeds, topo_dir)
            if not graphs:
                continue
            e2g = placement.contiguous(spec.n_experts, n).astype(np.int32)
            for phase, param in settings:
                t0 = time.time()

                def groups(phase=phase, param=param, n=n, e2g=e2g):
                    it = (grouping.prefill_groups(reqs, param, n) if phase == "prefill"
                          else grouping.decode_groups(reqs, param, n))
                    for grp in it:
                        yield grp, np.ascontiguousarray(e2g[grp.experts])

                _run_groups(groups, graphs, tolerances, param, None, writer, ["inference", model_key, phase, param])
                print(f"  {model_key} {phase} {param} n={n}: {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    writer.close()


def run_training(cfg, out_prefix: Path, degrees, seeds, tolerances, topo_dir: Path, tokens_per_gpu: int,
                 max_tokens: int | None = None) -> None:
    writer = _Writer(out_prefix, tolerances)
    for key in cfg.flame_models:
        spec = flame.MODELS[key]
        it = spec.iters[-1]  # final checkpoint
        experts = flame.load_checkpoint(spec, it, cfg.flame_dir, cfg.flame_row_group)
        if max_tokens:
            experts = experts[:, :max_tokens]
        for n in placement.valid_gpu_counts(flame.N_EXPERTS, cfg.n_gpus):
            graphs = graphs_for(n, degrees, seeds, topo_dir)
            if not graphs:
                continue
            e2g = placement.contiguous(flame.N_EXPERTS, n).astype(np.int32)
            t0 = time.time()

            def groups(n=n, e2g=e2g):
                for grp in grouping.chunk_groups(experts, tokens_per_gpu, n, "train"):
                    yield grp, np.ascontiguousarray(e2g[grp.experts])

            _run_groups(groups, graphs, tolerances, tokens_per_gpu, None, writer,
                        ["training", key, "train", tokens_per_gpu])
            print(f"  {key} n={n}: {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    writer.close()
