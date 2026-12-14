import numpy as np
import pytest

from moe_overlap import overlap, placement


def bitsets_from_sets(sets, n_gpus):
    bits = np.zeros((len(sets), (n_gpus + 63) // 64), dtype=np.uint64)
    for i, s in enumerate(sets):
        for g in s:
            bits[i, g >> 6] |= np.uint64(1 << (g & 63))
    return bits


def test_hand_made_example():
    # {0,1} twice, {0,2}, {0,1,2}, {3}, {4}
    bits = bitsets_from_sets([{0, 1}, {0, 1}, {0, 2}, {0, 1, 2}, {3}, {4}], 8)
    c = overlap.group_counts(bits)
    assert (c.tokens, c.pairs, c.distinct_sets, c.dest_sum) == (6, 15, 5, 11)
    assert c.pairs_identical == 1          # {0,1}-{0,1}
    assert c.pairs_one_swap == 2           # {0,1}-{0,2} twice; singletons {3},{4} do not count
    assert c.pairs_one_extra == 3          # {0,1}-{0,1,2} twice, {0,2}-{0,1,2}
    assert (c.tok_identical, c.tok_one_swap, c.tok_one_extra, c.tok_any) == (2, 3, 4, 4)
    assert c == overlap.brute_force_counts(bits)


def test_dest_bitsets_maps_experts_to_gpus():
    e2g = placement.contiguous(16, 4)  # 4 experts per GPU
    bits = overlap.dest_bitsets(np.array([[0, 5, 6, 15], [1, 2, 3, 0]]), e2g, 4)
    assert bits[:, 0].tolist() == [0b1011, 0b0001]
    assert overlap.set_sizes(bits).tolist() == [3, 1]
    excl = overlap.dest_bitsets(np.array([[0, 5, 6, 15], [1, 2, 3, 0]]), e2g, 4, exclude_gpu=0)
    assert excl[:, 0].tolist() == [0b1010, 0]


def test_empty_sets_are_counted_separately():
    bits = bitsets_from_sets([set(), set(), {1, 2}], 8)
    c = overlap.group_counts(bits)
    assert (c.empty, c.tokens, c.pairs, c.tok_identical) == (2, 1, 0, 0)


@pytest.mark.parametrize("n_experts,n_gpus,k", [(64, 8, 8), (128, 64, 8), (200, 100, 6), (256, 256, 8), (128, 32, 1)])
@pytest.mark.parametrize("exclude", [False, True])
def test_matches_brute_force_on_random_routing(n_experts, n_gpus, k, exclude):
    rng = np.random.default_rng(n_experts * 1000 + n_gpus + k + exclude)
    # Skewed expert popularity so that identical and near-identical sets actually occur.
    p = rng.zipf(1.6, n_experts).astype(float)
    p /= p.sum()
    experts = np.stack([rng.choice(n_experts, size=k, replace=False, p=p) for _ in range(150)])
    e2g = placement.contiguous(n_experts, n_gpus)
    bits = overlap.dest_bitsets(experts, e2g, n_gpus, exclude_gpu=3 if exclude else None)
    fast = overlap.group_counts(bits)
    assert fast == overlap.brute_force_counts(bits)


@pytest.mark.parametrize("k", [2, 3])
@pytest.mark.parametrize("exclude", [None, 64])
def test_matches_brute_force_heavy_overlap_across_words(k, exclude):
    # 130 GPUs -> 3 uint64 words; hot experts straddle word boundaries, and pairs of
    # hot experts share a GPU (2 experts per GPU) so set sizes vary.
    rng = np.random.default_rng(11 + k)
    hot = np.array([0, 1, 126, 127, 128, 129, 254, 259])  # GPUs 0, 0, 63, 63, 64, 64, 127, 129
    experts = np.stack([rng.choice(hot, size=k, replace=False) for _ in range(120)])
    bits = overlap.dest_bitsets(experts, placement.contiguous(260, 130), 130, exclude_gpu=exclude)
    fast = overlap.group_counts(bits)
    assert fast == overlap.brute_force_counts(bits)
    assert fast.pairs_identical > 0 and fast.pairs_one_extra > 0 and fast.pairs_one_swap > 0
    if exclude is not None and k == 2:
        assert fast.empty > 0  # tokens whose experts all sit on the excluded GPU


def test_counts_are_additive():
    a = overlap.OverlapCounts(groups=1, tokens=3, pairs=3, pairs_identical=1)
    b = overlap.OverlapCounts(groups=2, tokens=5, pairs=10, pairs_one_swap=4)
    s = a + b
    assert (s.groups, s.tokens, s.pairs, s.pairs_identical, s.pairs_one_swap) == (3, 8, 13, 1, 4)
