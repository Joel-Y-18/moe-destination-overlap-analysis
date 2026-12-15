"""The C multicast code against a pure-Python reference of the same rules."""

from collections import Counter, defaultdict

import numpy as np
import pytest

from moe_overlap import multicast, topology


def ref_steiner(g, src, terms):
    tree, in_tree, parent, edges = [src], {src}, {src: None}, 0
    remaining = list(terms)
    while remaining:
        done = [t for t in remaining if t in in_tree]
        if done:
            remaining.remove(done[0])
            continue
        _, t, u = min((int(g.dist[u, t]), t, u) for t in remaining for u in tree)
        cur = t
        while cur not in in_tree:
            nxt = int(g.nh[cur, u])
            parent[cur] = nxt
            in_tree.add(cur)
            tree.append(cur)
            edges += 1
            cur = nxt
        remaining.remove(t)
    first_hop = {}
    for t in terms:
        v = t
        while parent[v] != src:
            v = parent[v]
        assert v in set(g.adj[src].tolist())
        first_hop[t] = v
    return first_hop, edges


def key_bits(s):
    return (sum(1 << v for v in s if v < 64), sum(1 << (v - 64) for v in s if v >= 64))


def ref_process_group(g, src, gpus, tolerances, max_size):
    L, n_tok, _ = gpus.shape
    hist = np.zeros((len(tolerances), max_size + 1), dtype=np.int64)
    totals = np.zeros(5, dtype=np.int64)
    link_of = {int(v): i for i, v in enumerate(g.adj[src])}
    for l in range(L):
        sets = []
        for t in range(n_tok):
            s = frozenset(int(v) for v in gpus[l, t] if v != src)
            if s:
                sets.append(s)
            else:
                totals[1] += 1
        totals[0] += len(sets)
        per_link = [Counter() for _ in range(g.degree)]
        for s, c in Counter(sets).items():
            fh, edges = ref_steiner(g, src, sorted(s))
            totals[3] += edges * c
            totals[4] += len(s) * c
            branches = defaultdict(set)
            for d in s:
                branches[link_of[fh[d]]].add(d)
            for li, b in branches.items():
                per_link[li][frozenset(b)] += c
                totals[2] += c
        for li in range(g.degree):
            entries = sorted(per_link[li].items(), key=lambda e: (-e[1], key_bits(e[0])))
            for ti, T in enumerate(tolerances):
                batches = []  # [union, intersection, size, member sets]
                for s, c in entries:
                    best = None
                    if T > 0:
                        for j, b in enumerate(batches):
                            cost = len(b[0] | s) - len(b[1] & s)
                            if cost <= T and (best is None or cost < best[1] or (cost == best[1] and b[2] > best[2])):
                                best = (j, cost, b[2])
                    if best is not None:
                        b = batches[best[0]]
                        b[0], b[1], b[2] = b[0] | s, b[1] & s, b[2] + c
                        b[3].append(s)
                    else:
                        batches.append([set(s), set(s), c, [s]])
                for b in batches:
                    union = set().union(*b[3])
                    inter = set.intersection(*(set(x) for x in b[3]))
                    assert len(union) - len(inter) <= T  # the batch as a whole respects the tolerance
                    hist[ti, min(b[2], max_size)] += 1
    return hist, totals


@pytest.mark.parametrize("n,degree,seed", [(16, 4, 0), (32, 8, 1), (128, 4, 2), (128, 8, 0)])
def test_c_matches_reference(n, degree, seed, tmp_path):
    g = topology.expander(n, degree, seed, tmp_path)
    rng = np.random.default_rng(n + degree + seed)
    # skewed popularity so that identical and nearby sets occur; 2 experts per GPU so set sizes vary
    p = rng.zipf(1.5, 2 * n).astype(float)
    p /= p.sum()
    experts = np.stack([np.stack([rng.choice(2 * n, size=6, replace=False, p=p) for _ in range(80)])
                        for _ in range(2)])
    gpus = np.ascontiguousarray((experts // 2).astype(np.int32))
    tol = np.array([0, 2, 4], dtype=np.int32)
    for src in (0, n - 1):
        hist = np.zeros((3, 81), dtype=np.int64)
        totals = np.zeros(5, dtype=np.int64)
        multicast.process_group(g, src, gpus, tol, 80, hist, totals)
        ref_hist, ref_totals = ref_process_group(g, src, gpus, [0, 2, 4], 80)
        assert np.array_equal(totals, ref_totals)
        assert np.array_equal(hist, ref_hist)
        # every (token, link) use lands in exactly one batch, for every tolerance
        sizes = np.arange(81)
        assert all((hist[ti] * sizes).sum() == totals[2] for ti in range(3))
        assert hist[2].sum() <= hist[1].sum() <= hist[0].sum()


def test_expander_properties(tmp_path):
    for n, d in [(8, 4), (64, 8), (128, 4)]:
        g = topology.expander(n, d, 0, tmp_path)
        assert g.adj.shape == (n, d)
        assert all(v in g.adj[u] for v in range(n) for u in g.adj[v])  # links go both ways
        assert all(len(set(g.adj[v].tolist())) == d and v not in g.adj[v] for v in range(n))  # no repeats, loops
        for u in range(n):
            for v in range(n):
                if u != v:
                    w = int(g.nh[u, v])
                    assert w in g.adj[u] and g.dist[w, v] == g.dist[u, v] - 1
        again = topology.expander(n, d, 0, tmp_path)  # reloaded from the cache
        assert np.array_equal(g.adj, again.adj)
    with pytest.raises(ValueError):
        topology.expander(8, 8, 0, tmp_path)
