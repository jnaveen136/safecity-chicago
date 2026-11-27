"""Step 6: Chicago walking network -> compact arrays for fast routing.

    python -m safecity.graph                 # convert Data/chicago_walk_network.graphml
    python -m safecity.graph --download      # rebuild the graphml from OpenStreetMap first

OSMnx downloads every walkable street/path in Chicago from OpenStreetMap:
314,695 intersections (nodes) and 1,060,708 directed street segments (edges).

As a NetworkX MultiDiGraph that is ~5.8 GB of RAM, which is why the original
API could not run on a small server. Routing only needs, per edge: from-node,
to-node, length and which risk-grid cell it lies in. Stored as NumPy arrays
(artifacts/walk_graph.npz, ~20 MB) and searched with SciPy's compiled Dijkstra.
"""
import argparse

import numpy as np

from safecity.config import ARTIFACTS, DATA, lat_grid, lon_grid
from safecity.risk import N_LAT, N_LON

GRAPHML = DATA / "chicago_walk_network.graphml"
OUT = ARTIFACTS / "walk_graph.npz"


def download():
    import osmnx as ox
    G = ox.graph_from_place("Chicago, Illinois, USA", network_type="walk")
    ox.save_graphml(G, GRAPHML)
    return G


def convert(G) -> dict:
    nodes = np.fromiter(G.nodes, dtype=np.int64, count=G.number_of_nodes())
    index = {n: i for i, n in enumerate(nodes)}
    lat = np.array([G.nodes[n]["y"] for n in nodes])
    lon = np.array([G.nodes[n]["x"] for n in nodes])
    u, v, length = [], [], []
    for a, b, data in G.edges(data=True):
        u.append(index[a]); v.append(index[b]); length.append(float(data.get("length", 10.0)))
    u, v, length = np.array(u, np.int32), np.array(v, np.int32), np.array(length, np.float32)
    mid_lat, mid_lon = (lat[u] + lat[v]) / 2, (lon[u] + lon[v]) / 2
    cell_i = np.clip(lat_grid(mid_lat), 0, N_LAT - 1).astype(np.int16)
    cell_j = np.clip(lon_grid(mid_lon), 0, N_LON - 1).astype(np.int16)
    return dict(osmid=nodes, lat=lat.astype(np.float64), lon=lon.astype(np.float64),
                u=u, v=v, length=length, cell_i=cell_i, cell_j=cell_j)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    a = ap.parse_args()
    import osmnx as ox
    G = download() if a.download else ox.load_graphml(GRAPHML)
    arrays = convert(G)
    np.savez_compressed(OUT, **arrays)
    print(f"{len(arrays['osmid']):,} nodes, {len(arrays['u']):,} edges -> {OUT} "
          f"({OUT.stat().st_size / 1e6:.0f} MB)")
