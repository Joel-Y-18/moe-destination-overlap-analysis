"""Expander interconnects: random regular graphs with GPU i on node i.

For each GPU count n, degree d and seed, a random d-regular graph is drawn
(networkx, resampled until connected). Random regular graphs are expanders with
high probability; the second-largest adjacency eigenvalue lambda2 is recorded
(Ramanujan bound 2*sqrt(d-1)). Graphs are cached as JSON in topologies/.

Shortest-path tables for the Steiner heuristic:
  dist[u, v]  hop distance
  nh[u, v]    next node from u towards v on a shortest path (smallest id; nh[v, v] = v)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Graph:
    n: int
    degree: int
    seed: int
    adj: np.ndarray    # [n, degree] sorted neighbour ids
    dist: np.ndarray   # [n, n] int16
    nh: np.ndarray     # [n, n] int16
    lambda2: float
    diameter: int

    @property
    def name(self) -> str:
        return f"expander_n{self.n}_d{self.degree}_s{self.seed}"


def _tables(n: int, adj: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    dist = np.full((n, n), -1, dtype=np.int16)
    for s in range(n):
        dist[s, s] = 0
        frontier = [s]
        while frontier:
            nxt = []
            for u in frontier:
                for w in adj[u]:
                    if dist[s, w] < 0:
                        dist[s, w] = dist[s, u] + 1
                        nxt.append(w)
            frontier = nxt
    if (dist < 0).any():
        raise ValueError("graph is not connected")
    nh = np.zeros((n, n), dtype=np.int16)
    for u in range(n):
        for v in range(n):
            nh[u, v] = u if u == v else min(w for w in adj[u] if dist[w, v] == dist[u, v] - 1)
    return dist, nh


def _build(n: int, degree: int, seed: int, edges: list[tuple[int, int]]) -> Graph:
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    adj = [sorted(a) for a in adj]
    if any(len(a) != degree for a in adj):
        raise ValueError("graph is not regular")
    dist, nh = _tables(n, adj)
    a = np.zeros((n, n))
    for u in range(n):
        a[u, adj[u]] = 1
    eig = np.sort(np.linalg.eigvalsh(a))[::-1]
    return Graph(n, degree, seed, np.array(adj, dtype=np.int16), dist, nh, float(eig[1]), int(dist.max()))


def expander(n: int, degree: int, seed: int, cache_dir: Path | None = None) -> Graph:
    """Random connected degree-regular graph on n nodes, deterministic for (n, degree, seed)."""
    if degree >= n:
        raise ValueError(f"no {degree}-regular graph on {n} nodes without a full mesh")
    path = cache_dir / f"expander_n{n}_d{degree}_s{seed}.json" if cache_dir else None
    if path is not None and path.exists():
        d = json.loads(path.read_text())
        return _build(d["n"], d["degree"], d["seed"], [tuple(e) for e in d["edges"]])
    import networkx as nx

    for attempt in range(1000):
        g = nx.random_regular_graph(degree, n, seed=seed * 1000 + attempt)
        if nx.is_connected(g):
            break
    else:
        raise RuntimeError("no connected graph found")
    edges = sorted((min(u, v), max(u, v)) for u, v in g.edges())
    graph = _build(n, degree, seed, edges)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"n": n, "degree": degree, "seed": seed, "nx_seed": seed * 1000 + attempt,
                                    "lambda2": round(graph.lambda2, 4), "diameter": graph.diameter,
                                    "edges": edges}))
    return graph
