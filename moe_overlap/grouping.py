"""Which tokens sit on the same source GPU before dispatch.

The traces do not record batching, so co-location is modelled:

* prefill: prompts are concatenated in manifest order and cut into chunks of
  ``tokens_per_gpu`` tokens (chunked prefill; a prompt may span two chunks).
  The trace paper fills batches the same way, adding requests in order.
* decode: continuous batching with ``batch_size`` slots. Each iteration takes
  the next generated token of every active request; a finished request's slot
  is refilled with the next request. Only full iterations are kept, so every
  decode group has exactly ``batch_size`` tokens.

Groups are assigned to source GPUs round-robin. The source GPU only matters
when local destinations are excluded.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from .traces import RequestTrace


@dataclass
class Group:
    phase: str          # "prefill" or "decode"
    index: int          # chunk number (prefill) or iteration number (decode)
    source_gpu: int
    experts: np.ndarray  # [L, n, k] expert ids of the n tokens on this GPU


def _check_same_layers(traces: list[RequestTrace]) -> None:
    if traces and any(not np.array_equal(t.moe_layers, traces[0].moe_layers) for t in traces):
        raise ValueError("requests have different MoE layers; group requests of one model only")


def chunk_groups(stream: np.ndarray, tokens_per_gpu: int, n_gpus: int, phase: str,
                 drop_last: bool = True) -> Iterator[Group]:
    """Consecutive chunks of a token stream [L, T, k], one chunk per source GPU."""
    total = stream.shape[1]
    n_chunks = total // tokens_per_gpu if drop_last else -(-total // tokens_per_gpu)
    for i in range(n_chunks):
        yield Group(phase, i, i % n_gpus, stream[:, i * tokens_per_gpu:(i + 1) * tokens_per_gpu])


def prefill_groups(traces: list[RequestTrace], tokens_per_gpu: int, n_gpus: int,
                   drop_last: bool = True) -> Iterator[Group]:
    _check_same_layers(traces)
    if not traces:
        return
    stream = np.concatenate([t.prefill for t in traces], axis=1)  # [L, T_total, k]
    yield from chunk_groups(stream, tokens_per_gpu, n_gpus, "prefill", drop_last)


def decode_groups(traces: list[RequestTrace], batch_size: int, n_gpus: int) -> Iterator[Group]:
    _check_same_layers(traces)
    queue = iter(t for t in traces if t.decode.shape[1] > 0)
    slots: list[list] = []  # [trace, next decode step]
    for t in queue:
        slots.append([t, 0])
        if len(slots) == batch_size:
            break
    iteration = 0
    while len(slots) == batch_size:
        experts = np.stack([t.decode[:, s] for t, s in slots], axis=1)  # [L, batch_size, k]
        yield Group("decode", iteration, iteration % n_gpus, experts)
        iteration += 1
        refreshed = []
        for t, s in slots:
            if s + 1 < t.decode.shape[1]:
                refreshed.append([t, s + 1])
            else:
                nxt = next(queue, None)
                if nxt is not None:
                    refreshed.append([nxt, 0])
        slots = refreshed
