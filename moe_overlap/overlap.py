"""Destination-GPU sets and how much they overlap among tokens on one source GPU.

A token's destination set is the set of GPUs hosting its top-k experts, without
the source GPU (local experts need no transfer). Two tokens with destination
sets A and B on the same source GPU (same layer, same group) differ by

    extras(A, B) = |A ∪ B| - |A ∩ B|

and are within tolerance T when extras(A, B) <= T. Reported:

* identical:   T = 0 (A == B)
* within_two:  T = 2, which includes identical sets. extras = 1: one set is the
  other plus one GPU; extras = 2: one set is the other plus two GPUs, or the
  sets have equal size and differ in one GPU each.

Tokens whose experts all sit on the source GPU have an empty set; they are
counted in ``empty`` and left out of every other count.

Everything is counted exactly, per token ("has at least one partner within T
in its group") and per unordered token pair, without comparing all pairs: sets
are hashed together with their single and double deletion signatures (the set
minus one or two GPUs).
* extras 1:              the smaller set equals a single deletion of the larger
* extras 2, equal size:  the two sets share one single deletion (A ∩ B)
* extras 2, sizes differ by two: the smaller set equals a double deletion of the larger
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
    tokens: int = 0            # tokens with a non-empty destination set
    empty: int = 0             # tokens whose experts all sit on the source GPU
    dest_sum: int = 0          # sum of destination-set sizes; mean set size = dest_sum / tokens
    distinct_sets: int = 0     # sum over groups of the number of distinct sets
    tok_identical: int = 0     # tokens with >= 1 partner at 0 extras
    tok_within_two: int = 0    # tokens with >= 1 partner at <= 2 extras
    pairs: int = 0
    pairs_identical: int = 0
    pairs_within_two: int = 0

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


def _bit(g: np.ndarray) -> np.ndarray:
    return np.left_shift(np.uint64(1), (g & 63).astype(np.uint64))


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
    out.pairs_identical = int((c * (c - 1) // 2).sum())
    out.tok_identical = int(c[c >= 2].sum())

    # Elements of every distinct set, in order: (owner d, GPU g).
    unpacked = np.unpackbits(np.ascontiguousarray(uniq).view(np.uint8).reshape(D, -1), axis=1, bitorder="little")
    d_idx, g = np.nonzero(unpacked)
    M = len(d_idx)
    set_size = np.bincount(d_idx, minlength=D)

    # Single deletions: set minus one GPU.
    sig1 = uniq[d_idx].copy()
    sig1[np.arange(M), g >> 6] ^= _bit(g)

    # Double deletions of sets with >= 3 GPUs: set minus two GPUs.
    pos = np.arange(M) - np.repeat(np.cumsum(set_size) - set_size, set_size)
    kmax = int(set_size.max())
    elems = np.full((D, kmax), -1, dtype=np.int64)
    elems[d_idx, pos] = g
    sig2_parts, owner2_parts = [], []
    for i in range(kmax):
        for j in range(i + 1, kmax):
            rows = np.nonzero(set_size > max(j, 2))[0]
            if not len(rows):
                continue
            s = uniq[rows].copy()
            r = np.arange(len(rows))
            for col in (i, j):
                gg = elems[rows, col]
                s[r, gg >> 6] ^= _bit(gg)
            sig2_parts.append(s)
            owner2_parts.append(rows)
    W = uniq.shape[1]
    sig2 = np.concatenate(sig2_parts) if sig2_parts else np.zeros((0, W), dtype=np.uint64)
    owner2 = np.concatenate(owner2_parts) if owner2_parts else np.zeros(0, dtype=np.int64)

    # One id space for full sets and both kinds of signatures.
    _, inv, _ = _unique_rows(np.concatenate([uniq, sig1, sig2]))
    fid, sid1, sid2 = inv[:D], inv[D:D + M], inv[D + M:]
    n_ids = int(inv.max()) + 1
    full_by_id = np.bincount(fid, weights=c, minlength=n_ids)    # tokens whose set has this id

    # extras = 1: sets differ by one GPU.
    t1 = np.bincount(sid1, weights=c[d_idx], minlength=n_ids)    # tokens having this single deletion
    sup1 = t1[fid]                                               # tokens with one GPU more
    sub1 = np.bincount(d_idx, weights=full_by_id[sid1], minlength=D)  # tokens with one GPU less
    pairs_one = (c * sub1).sum()

    # extras = 2, equal size: different sets sharing a single deletion.
    s2 = np.bincount(sid1, weights=c[d_idx] ** 2, minlength=n_ids)
    pairs_swap = ((t1 ** 2 - s2) / 2).sum()
    swap_partner = ((t1[sid1] - c[d_idx]) > 0).astype(np.float64)
    has_swap = np.bincount(d_idx, weights=swap_partner, minlength=D) > 0

    # extras = 2, sizes differ by two: one set is the other plus two GPUs.
    t2 = np.bincount(sid2, weights=c[owner2], minlength=n_ids)   # tokens having this double deletion
    sup2 = t2[fid]
    sub2 = np.bincount(owner2, weights=full_by_id[sid2], minlength=D)
    pairs_sub2 = (c * sub2).sum()

    within = (c >= 2) | (sup1 + sub1 > 0) | has_swap | (sup2 + sub2 > 0)
    out.tok_within_two = int(c[within].sum())
    out.pairs_within_two = out.pairs_identical + int(np.rint(pairs_one + pairs_swap + pairs_sub2))
    return out


def brute_force_counts(bits: np.ndarray) -> OverlapCounts:
    """O(n^2) reference implementation of group_counts, for tests."""
    sets = [frozenset(int(i) for i in np.nonzero(np.unpackbits(row.view(np.uint8), bitorder="little"))[0]) for row in bits]
    out = OverlapCounts(groups=1, empty=sum(1 for s in sets if not s))
    sets = [s for s in sets if s]
    n = len(sets)
    out.tokens, out.dest_sum, out.distinct_sets = n, sum(len(s) for s in sets), len(set(sets))
    out.pairs = n * (n - 1) // 2
    ident, within = [False] * n, [False] * n
    for i in range(n):
        for j in range(i + 1, n):
            extras = len(sets[i] | sets[j]) - len(sets[i] & sets[j])
            if extras == 0:
                out.pairs_identical += 1
                ident[i] = ident[j] = True
            if extras <= 2:
                out.pairs_within_two += 1
                within[i] = within[j] = True
    out.tok_identical, out.tok_within_two = sum(ident), sum(within)
    return out
