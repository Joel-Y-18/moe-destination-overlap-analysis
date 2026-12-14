import numpy as np
import pytest

from moe_overlap import grouping, placement
from moe_overlap.traces import RequestTrace


def test_contiguous_placement():
    assert placement.contiguous(8, 4).tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
    assert placement.contiguous(256, 256).tolist() == list(range(256))
    with pytest.raises(ValueError):
        placement.contiguous(384, 256)
    assert placement.valid_gpu_counts(384, [8, 16, 32, 64, 128, 256]) == [8, 16, 32, 64, 128]


def trace(prompt_tokens, gen_tokens, layers=2, k=2, start=0):
    """Request whose token t routes to experts (start+t, start+t+1) at every layer."""
    pre = np.stack([np.stack([[start + t, start + t + 1] for t in range(prompt_tokens)])] * layers)
    dec = np.stack([np.stack([[1000 + start + t, 1001 + start + t] for t in range(gen_tokens)])] * layers) \
        if gen_tokens else np.zeros((layers, 0, k))
    return RequestTrace(np.arange(layers), pre.astype(np.uint16), dec.astype(np.uint16))


def test_prefill_chunks_concatenate_prompts_in_order():
    reqs = [trace(5, 0, start=0), trace(4, 0, start=100), trace(3, 0, start=200)]  # 12 tokens
    groups = list(grouping.prefill_groups(reqs, tokens_per_gpu=5, n_gpus=2))
    assert [g.experts.shape for g in groups] == [(2, 5, 2), (2, 5, 2)]  # last partial chunk dropped
    assert groups[1].experts[0, :, 0].tolist() == [100, 101, 102, 103, 200]  # chunk spans two prompts
    assert [g.source_gpu for g in groups] == [0, 1]
    assert len(list(grouping.prefill_groups(reqs, 5, 2, drop_last=False))) == 3


def test_decode_continuous_batching_refills_slots():
    # batch of 2 slots; generated lengths 3, 1, 2, 1
    reqs = [trace(1, 3, start=0), trace(1, 1, start=10), trace(1, 2, start=20), trace(1, 1, start=30)]
    groups = list(grouping.decode_groups(reqs, batch_size=2, n_gpus=4))
    firsts = [g.experts[0, :, 0].tolist() for g in groups]
    # iteration 0: r0 step0, r1 step0 | 1: r0 step1, r2 step0 | 2: r0 step2, r2 step1 | 3: r3 step0 only -> dropped
    assert firsts == [[1000, 1010], [1001, 1020], [1002, 1021]]
    assert all(g.experts.shape == (2, 2, 2) for g in groups)
    assert [g.source_gpu for g in groups] == [0, 1, 2]
