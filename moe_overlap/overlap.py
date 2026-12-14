"""Destination-GPU sets and how much they overlap among tokens on one source GPU.

A token's destination set is the set of GPUs hosting its top-k experts, without
the source GPU (local experts need no transfer). Two tokens with destination
sets A and B on the same source GPU (same layer, same group) differ by

    extras(A, B) = |A ∪ B| - |A ∩ B|

* identical:  extras == 0 (A == B)
* one_extra:  extras == 1, i.e. they overlap on all destinations except one
  (one set is the other plus one GPU)

Tokens whose experts all sit on the source GPU have an empty set; they are
counted in ``empty`` and left out of every other count.

Everything is counted exactly, per token ("has at least one partner of this
kind in its group") and per unordered token pair, without comparing all pairs:
sets are hashed together with their deletion signatures (the set minus one
GPU). A one_extra pair has the smaller set equal to a deletion signature of the
larger one.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields

import numpy as np


def dest_bitsets(experts: np.ndarray, expert_to_gpu: np.ndarray, n_gpus: int,
                 exclude_gpu: int | None = None) -> np.ndarray:
    """experts [n, k] -> destination sets as bitsets [n, ceil(n_gpus/64)] of uint64."""
    gpus = np.asarray(expert_to_gpu)[np.asarray(experts, dtype=np.int64)]
    n, k = gpus.shape
    bits = np.zeros((n, (n_gpus + 63) // 64), dtype=np.uint64)
    rows = np.arange(n)
    word = gpus >> 6
    mask = np.left_shift(np.uint64(1), (gpus & 63).astype(np.uint64))
    for j in range(k):  # within one column every row appears once, so |= is safe
        bits[rows, word[:, j]] |= mask[:, j]
    if exclude_gpu is not None:
        bits[:, exclude_gpu >> 6] &= ~np.uint64(1 << (exclude_gpu & 63))
    return bits


def set_sizes(bits: np.ndarray) -> np.ndarray:
    return np.bitwise_count(bits).sum(axis=1).astype(np.int64)


@dataclass
class OverlapCounts:
    """Additive counts: sum them over groups and layers, then take ratios."""
    groups: int = 0
    tokens: int = 0          # tokens with a non-empty destination set
    empty: int = 0           # tokens whose experts all sit on the source GPU
    dest_sum: int = 0        # sum of destination-set sizes; mean set size = dest_sum / tokens
    distinct_sets: int = 0   # sum over groups of the number of distinct sets
    tok_identical: int = 0   # tokens with >= 1 partner at 0 extras
    tok_one_extra: int = 0   # tokens with >= 1 partner at exactly 1 extra
    tok_within_one: int = 0  # tokens with >= 1 partner at <= 1 extra
    pairs: int = 0
    pairs_identical: int = 0
    pairs_one_extra: int = 0

    def __add__(self, other: "OverlapCounts") -> "OverlapCounts":
        return OverlapCounts(*(a + b for a, b in zip(self.astuple(), other.astuple())))

    def astuple(self) -> tuple[int, ...]:
        return tuple(getattr(self, f.name) for f in fields(self))

    def asdict(self) -> dict[str, int]:
        return asdict(self)


def _unique_rows(rows: np.ndarray):
    if rows.shape[1] == 1:
        uniq, inv, counts = np.unique(rows[:, 0], return_inverse=True, return_counts=True)
        return uniq[:, None], inv.reshape(-1), counts
    uniq, inv, counts = np.unique(rows, axis=0, return_inverse=True, return_counts=True)
    return uniq, inv.reshape(-1), counts


def group_counts(bits: np.ndarray) -> OverlapCounts:
    """Overlap counts for the tokens of one group at one layer."""
    sizes = set_sizes(bits)
    keep = sizes > 0
    out = OverlapCounts(groups=1, empty=int((~keep).sum()))
    bits, sizes = bits[keep], sizes[keep]
    n = len(bits)
    if n == 0:
        return out
    out.tokens = n
    out.dest_sum = int(sizes.sum())
    out.pairs = n * (n - 1) // 2

    uniq, _, counts = _unique_rows(bits)  # D distinct sets with multiplicities
    D = len(uniq)
    c = counts.astype(np.int64)
    out.distinct_sets = D
    out.tok_identical = int(c[c >= 2].sum())
    out.pairs_identical = int((c * (c - 1) // 2).sum())

    # Deletion signatures of every distinct set: (owner d, removed GPU g).
    unpacked = np.unpackbits(np.ascontiguousarray(uniq).view(np.uint8).reshape(D, -1), axis=1, bitorder="little")
    d_idx, g = np.nonzero(unpacked)
    sigs = uniq[d_idx].copy()
    sigs[np.arange(len(d_idx)), g >> 6] ^= np.left_shift(np.uint64(1), (g & 63).astype(np.uint64))

    # One id space for full sets and signatures.
    _, inv, _ = _unique_rows(np.concatenate([uniq, sigs]))
    fid, sid = inv[:D], inv[D:]
    n_ids = int(inv.max()) + 1

    t_sig = np.bincount(sid, weights=c[d_idx], minlength=n_ids)     # tokens having this signature
    full_by_id = np.bincount(fid, weights=c, minlength=n_ids)       # tokens whose set has this id
    sup = t_sig[fid]                                                # tokens with one GPU more
    sub = np.bincount(d_idx, weights=full_by_id[sid], minlength=D)  # tokens with one GPU less
    has_one_extra = (sup + sub) > 0
    out.pairs_one_extra = int(np.rint((c * sub).sum()))
    out.tok_one_extra = int(c[has_one_extra].sum())
    out.tok_within_one = int(c[has_one_extra | (c >= 2)].sum())
    return out


def brute_force_counts(bits: np.ndarray) -> OverlapCounts:
    """O(n^2) reference implementation of group_counts, for tests."""
    sets = [frozenset(int(i) for i in np.nonzero(np.unpackbits(row.view(np.uint8), bitorder="little"))[0]) for row in bits]
    out = OverlapCounts(groups=1, empty=sum(1 for s in sets if not s))
    sets = [s for s in sets if s]
    n = len(sets)
    out.tokens, out.dest_sum, out.distinct_sets = n, sum(len(s) for s in sets), len(set(sets))
    out.pairs = n * (n - 1) // 2
    ident, one = [False] * n, [False] * n
    for i in range(n):
        for j in range(i + 1, n):
            extras = len(sets[i] | sets[j]) - len(sets[i] & sets[j])
            if extras == 0:
                out.pairs_identical += 1
                ident[i] = ident[j] = True
            elif extras == 1:
                out.pairs_one_extra += 1
                one[i] = one[j] = True
    out.tok_identical, out.tok_one_extra = sum(ident), sum(one)
    out.tok_within_one = sum(a or b for a, b in zip(ident, one))
    return out
