"""Destination-GPU sets and how much they overlap among tokens on one source GPU.

For a token, its destination set is the set of GPUs hosting its top-k experts.
Two tokens A, B on the same source GPU (same layer, same group) are compared:

* identical : A == B
* one_extra : the sets differ by exactly one destination (|A ^ B| == 1)
* one_swap  : equal size >= 2, sharing all but one destination each
              (|A| == |B| >= 2 and |A & B| == |A| - 1)

"Overlap on all destinations except one" is one_extra or one_swap.

Everything is counted exactly, both per token ("has at least one partner of
this kind in its group") and per unordered token pair. Nothing is O(n^2):
sets are hashed together with their deletion signatures (the set minus one
destination). A one_swap pair shares exactly one deletion signature (A & B);
a one_extra pair has the smaller set equal to a deletion signature of the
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
    tokens: int = 0           # tokens with a non-empty destination set
    empty: int = 0            # tokens whose destinations were all excluded (exclude_source only)
    dest_sum: int = 0         # sum of destination-set sizes; mean set size = dest_sum / tokens
    distinct_sets: int = 0    # sum over groups of the number of distinct sets
    tok_identical: int = 0
    tok_one_extra: int = 0
    tok_one_swap: int = 0
    tok_any: int = 0          # identical or one_extra or one_swap
    pairs: int = 0
    pairs_identical: int = 0
    pairs_one_extra: int = 0
    pairs_one_swap: int = 0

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
    owner_c = c[d_idx]
    owner_size = np.bitwise_count(uniq).sum(axis=1)[d_idx]

    # one_swap: different sets of equal size >= 2 sharing a signature.
    swap_m = owner_size >= 2
    t_swap = np.bincount(sid[swap_m], weights=owner_c[swap_m], minlength=n_ids)
    s2_swap = np.bincount(sid[swap_m], weights=owner_c[swap_m] ** 2, minlength=n_ids)
    out.pairs_one_swap = int(np.rint(((t_swap ** 2 - s2_swap) / 2).sum()))
    swap_partner = (swap_m & (t_swap[sid] - owner_c > 0)).astype(np.float64)
    has_swap = np.bincount(d_idx, weights=swap_partner, minlength=D) > 0

    # one_extra: a set equal to a signature of another set (one destination more).
    t_all = np.bincount(sid, weights=owner_c, minlength=n_ids)   # tokens having signature id
    full_by_id = np.bincount(fid, weights=c, minlength=n_ids)    # tokens whose full set has id
    sup = t_all[fid]                                             # tokens with one destination more
    sub = np.bincount(d_idx, weights=full_by_id[sid], minlength=D)  # tokens with one destination less
    has_extra = (sup + sub) > 0
    out.pairs_one_extra = int(np.rint((c * sub).sum()))

    out.tok_one_extra = int(c[has_extra].sum())
    out.tok_one_swap = int(c[has_swap].sum())
    out.tok_any = int(c[has_extra | has_swap | (c >= 2)].sum())
    return out


def brute_force_counts(bits: np.ndarray) -> OverlapCounts:
    """O(n^2) reference implementation of group_counts, for tests."""
    sets = [frozenset(int(i) for i in np.nonzero(np.unpackbits(row.view(np.uint8), bitorder="little"))[0]) for row in bits]
    out = OverlapCounts(groups=1, empty=sum(1 for s in sets if not s))
    sets = [s for s in sets if s]
    n = len(sets)
    out.tokens, out.dest_sum, out.distinct_sets = n, sum(len(s) for s in sets), len(set(sets))
    out.pairs = n * (n - 1) // 2
    flags = [[False, False, False] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            a, b = sets[i], sets[j]
            kind = None
            if a == b:
                kind = 0
            elif len(a ^ b) == 1:
                kind = 1
            elif len(a) == len(b) >= 2 and len(a & b) == len(a) - 1:
                kind = 2
            if kind is not None:
                flags[i][kind] = flags[j][kind] = True
                if kind == 0:
                    out.pairs_identical += 1
                elif kind == 1:
                    out.pairs_one_extra += 1
                else:
                    out.pairs_one_swap += 1
    out.tok_identical = sum(f[0] for f in flags)
    out.tok_one_extra = sum(f[1] for f in flags)
    out.tok_one_swap = sum(f[2] for f in flags)
    out.tok_any = sum(any(f) for f in flags)
    return out
