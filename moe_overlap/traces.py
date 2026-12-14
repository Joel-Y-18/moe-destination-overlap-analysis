"""Parsing one request file of the trace dataset.

File format (from the dataset card): a JSON list with one element per output
token. Element 0 is the prefill: for every layer, a [num_prompt_tokens, top_k]
matrix of selected expert ids (null for dense layers). Elements 1.. are decode
steps (at most 128): for every layer, the top_k experts of that one token.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:  # optional, ~3x faster JSON parsing
    import orjson as _orjson
except ImportError:  # pragma: no cover
    _orjson = None


class TraceFormatError(ValueError):
    pass


@dataclass
class RequestTrace:
    moe_layers: np.ndarray  # [L] model layer index of each MoE layer that has routing
    prefill: np.ndarray     # [L, T, k] expert ids of the T prompt tokens
    decode: np.ndarray      # [L, D, k] expert ids of the D generated tokens (D <= 128)
    dropped_last_step: bool = False  # final decode step was incomplete (some layers missing) and dropped

    @property
    def top_k(self) -> int:
        return int(self.prefill.shape[2])


def _layer_number(key) -> int:
    if isinstance(key, int):
        return key
    match = re.search(r"\d+", str(key))
    if match is None:
        raise TraceFormatError(f"cannot read a layer number from key {key!r}")
    return int(match.group())


def _selected(value):
    if isinstance(value, dict):  # tolerate {"selected_experts": [...]} wrappers
        value = value.get("selected_experts")
    return value


def parse(obj) -> RequestTrace:
    if not isinstance(obj, list) or not obj or not isinstance(obj[0], dict):
        raise TraceFormatError("expected a non-empty list of per-output-token objects")
    first = obj[0]
    keys = sorted((k for k, v in first.items() if _selected(v) is not None), key=_layer_number)
    if not keys:
        raise TraceFormatError("prefill element has no MoE layer with expert selections")
    pre = []
    for k in keys:
        arr = np.asarray(_selected(first[k]), dtype=np.int64)
        if arr.ndim == 1:  # a one-token prompt may be stored flat
            arr = arr[None, :]
        if arr.ndim != 2:
            raise TraceFormatError(f"prefill layer {k}: expected a 2-D matrix, got shape {arr.shape}")
        pre.append(arr)
    if len({a.shape for a in pre}) != 1:
        raise TraceFormatError(f"prefill layers differ in shape: {sorted({a.shape for a in pre})}")
    prefill = np.stack(pre)
    top_k = prefill.shape[2]

    steps = []
    dropped_last = False
    for i, step in enumerate(obj[1:], start=1):
        if not isinstance(step, dict):
            raise TraceFormatError(f"decode element {i} is not an object")
        if any(_selected(step.get(k)) is None for k in keys):
            # Seen in a few DeepSeek-R1 files: logging stopped partway through the final token.
            if i == len(obj) - 1:
                dropped_last = True
                break
            raise TraceFormatError(f"decode element {i} of {len(obj) - 1} lacks some MoE layers")
        row = []
        for k in keys:
            arr = np.asarray(_selected(step.get(k)), dtype=np.int64).reshape(-1)
            if arr.size != top_k:
                raise TraceFormatError(f"decode element {i}, layer {k}: expected {top_k} experts, got {arr.size}")
            row.append(arr)
        steps.append(row)
    decode = (np.asarray(steps, dtype=np.int64).transpose(1, 0, 2) if steps
              else np.zeros((len(keys), 0, top_k), dtype=np.int64))

    if prefill.min(initial=0) < 0 or decode.min(initial=0) < 0:
        raise TraceFormatError("negative expert id")
    return RequestTrace(
        moe_layers=np.asarray([_layer_number(k) for k in keys], dtype=np.int32),
        prefill=prefill.astype(np.uint16),
        decode=decode.astype(np.uint16),
        dropped_last_step=dropped_last,
    )


def load(path: Path, cache_dir: Path | None = None, rel: str | None = None) -> RequestTrace:
    """Parse a request file, using an .npz cache under cache_dir when given."""
    cache = (cache_dir / f"{rel or Path(path).name}.npz") if cache_dir is not None else None
    if cache is not None and cache.exists() and cache.stat().st_mtime >= Path(path).stat().st_mtime:
        with np.load(cache) as z:
            return RequestTrace(z["moe_layers"], z["prefill"], z["decode"], bool(z["dropped_last_step"]))
    raw = Path(path).read_bytes()
    trace = parse(_orjson.loads(raw) if _orjson is not None else json.loads(raw))
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_name(cache.name + ".tmp.npz")
        np.savez(tmp, moe_layers=trace.moe_layers, prefill=trace.prefill, decode=trace.decode,
                 dropped_last_step=trace.dropped_last_step)
        tmp.replace(cache)
    return trace


def check(trace: RequestTrace, n_experts: int, top_k: int, n_moe_layers: int | None = None) -> list[str]:
    """Problems found when comparing a trace with the model spec (empty list = consistent)."""
    problems = []
    if n_moe_layers is not None and len(trace.moe_layers) != n_moe_layers:
        problems.append(f"{len(trace.moe_layers)} MoE layers, spec says {n_moe_layers}")
    if trace.top_k != top_k:
        problems.append(f"top_k is {trace.top_k}, spec says {top_k}")
    hi = max(int(trace.prefill.max(initial=0)), int(trace.decode.max(initial=0)))
    if hi >= n_experts:
        problems.append(f"expert id {hi} >= n_experts {n_experts}")
    rows = np.concatenate([trace.prefill.reshape(-1, trace.top_k), trace.decode.reshape(-1, trace.top_k)])
    if trace.top_k > 1 and len(rows):
        srt = np.sort(rows, axis=1)
        dup = np.any(srt[:, 1:] == srt[:, :-1], axis=1).mean()
        if dup > 0:
            problems.append(f"{dup:.2%} of tokens repeat an expert within their top-k")
    return problems
