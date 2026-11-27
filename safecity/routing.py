"""Crime-aware routing: Dijkstra on the walking network with danger-weighted edges.

edge cost = length_m x (1 + DANGER_PENALTY x danger)      danger in 0..1

danger comes from the risk grid for the chosen hour, recomputed with the
user's category weights (e.g. care a lot about violent crime, little about
drugs), log-compressed, smoothed over the 3x3 neighbouring cells (a walker is
affected by the surrounding blocks too) and normalised to 0..1 across all
hours so that 3 am really is more dangerous than 3 pm.

With DANGER_PENALTY = 5 a street in the most dangerous cell "feels" 6x
longer, so the safest route accepts detours that avoid hotspots.
"""
from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from safecity.config import ARTIFACTS, CATEGORIES, DEFAULT_USER_WEIGHTS

DANGER_PENALTY = 5.0


class Router:
    def __init__(self, graph_path=ARTIFACTS / "walk_graph.npz", grid_path=ARTIFACTS / "grid_risk.npz"):
        g = np.load(graph_path)
        self.lat, self.lon = g["lat"], g["lon"]
        self.u, self.v, self.length = g["u"], g["v"], g["length"].astype(np.float64)
        self.cell_i, self.cell_j = g["cell_i"], g["cell_j"]
        self.n = len(self.lat)
        self.risk = np.load(grid_path)["risk"]                        # [hour, category, lat, lon]
        # metres-ish projection for nearest-node search
        self._xy = np.c_[self.lon * 83_000, self.lat * 110_540]
        self.tree = cKDTree(self._xy)
        self.length_graph = self._matrix(self.length)

    def _matrix(self, cost: np.ndarray) -> csr_matrix:
        # Parallel edges between the same two nodes: keep the cheapest (what Dijkstra would use).
        order = np.lexsort((cost, self.v, self.u))
        u, v, c = self.u[order], self.v[order], cost[order]
        first = np.r_[True, (u[1:] != u[:-1]) | (v[1:] != v[:-1])]
        return csr_matrix((c[first], (u[first], v[first])), shape=(self.n, self.n))

    @lru_cache(maxsize=32)
    def _danger_grids(self, weights: tuple) -> np.ndarray:
        """danger[hour, lat, lon] in 0..1 for these category weights (cached)."""
        w = np.array(weights, np.float32)[None, :, None, None] / 10.0
        r = np.log1p((self.risk * w).sum(axis=1))                     # [hour, lat, lon]
        padded = np.pad(r, ((0, 0), (1, 1), (1, 1)))
        smooth = sum(padded[:, 1 + di:padded.shape[1] - 1 + di, 1 + dj:padded.shape[2] - 1 + dj]
                     for di in (-1, 0, 1) for dj in (-1, 0, 1)) / 9.0
        return smooth / max(float(smooth.max()), 1e-9)

    def edge_danger(self, hour: int, weights: dict | None = None) -> np.ndarray:
        weights = {**DEFAULT_USER_WEIGHTS, **(weights or {})}
        grid = self._danger_grids(tuple(float(weights[c]) for c in CATEGORIES))[hour % 24]
        return grid[self.cell_i, self.cell_j]

    def nearest_node(self, lat: float, lon: float) -> tuple[int, float]:
        dist, idx = self.tree.query([lon * 83_000, lat * 110_540])
        return int(idx), float(dist)

    def _path(self, graph: csr_matrix, s: int, t: int) -> list[int]:
        _, pred = dijkstra(graph, directed=True, indices=s, return_predecessors=True)
        if pred[t] < 0 and s != t:
            return []
        path = [t]
        while path[-1] != s:
            path.append(int(pred[path[-1]]))
        return path[::-1]

    def _stats(self, path: list[int], danger: np.ndarray) -> dict:
        if len(path) < 2:
            return {"length_km": 0.0, "avg_safety": 10.0, "max_danger": 0.0}
        lookup = {}
        # cheapest edge for each consecutive pair (same rule as the matrix)
        pairs = set(zip(path[:-1], path[1:]))
        mask = np.fromiter(((a, b) in pairs for a, b in zip(self.u, self.v)), bool, len(self.u)) \
            if len(pairs) < 50 else np.isin(self.u, path) & np.isin(self.v, path)
        for e in np.flatnonzero(mask):
            k = (int(self.u[e]), int(self.v[e]))
            if k in pairs and (k not in lookup or self.length[e] < self.length[lookup[k]]):
                lookup[k] = e
        edges = np.array([lookup[p] for p in zip(path[:-1], path[1:])])
        L = self.length[edges]
        d = danger[edges]
        return {"length_km": round(float(L.sum()) / 1000, 2),
                "avg_safety": round(10 * (1 - float((L * d).sum() / L.sum())), 2),  # length-weighted
                "max_danger": round(float(d.max()), 3)}

    def route(self, s_lat, s_lon, e_lat, e_lon, hour=22, weights=None) -> dict:
        s, ds = self.nearest_node(s_lat, s_lon)
        t, dt = self.nearest_node(e_lat, e_lon)
        danger = self.edge_danger(hour, weights)
        safe_graph = self._matrix(self.length * (1 + DANGER_PENALTY * danger))
        out = {"snap_distance_m": [round(ds), round(dt)]}
        for name, graph in [("safest", safe_graph), ("shortest", self.length_graph)]:
            p = self._path(graph, s, t)
            out[name] = {"coords": [[float(self.lat[i]), float(self.lon[i])] for i in p],
                         "stats": self._stats(p, danger)}
        if out["shortest"]["stats"]["length_km"]:
            out["detour_pct"] = round(100 * (out["safest"]["stats"]["length_km"]
                                             / out["shortest"]["stats"]["length_km"] - 1), 1)
        return out
