"""Step 2: crime hotspots with HDBSCAN.

    python -m safecity.hotspots

HDBSCAN groups crimes that are densely packed in space. Each crime gets:
  cluster       hotspot id, or -1 = "noise" (an isolated crime, not part of a hotspot)
  cluster_prob  how strongly it belongs to its hotspot (0..1; 0 for noise)

`cluster_prob` is used as a weight in the risk score: a crime inside a
persistent hotspot says more about future danger than an isolated one.
Clustering runs on all 1.08M points in metres (lat/lon degrees are not
equal-distance units: 1 deg longitude is ~83 km here, 1 deg latitude ~111 km).
"""
import time

import hdbscan
import numpy as np
import pandas as pd

from safecity.config import DATA

MIN_CLUSTER_SIZE = 1000   # a hotspot needs >= 1000 crimes over 4.4 years (~0.6/day)
MIN_SAMPLES = 50          # higher = more conservative; more points labelled noise


def to_metres(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    lat0 = np.radians(41.84)
    return np.c_[(lon + 87.73) * 111_320 * np.cos(lat0), (lat - 41.84) * 110_540]


def cluster(df: pd.DataFrame) -> pd.DataFrame:
    X = to_metres(df["latitude"].to_numpy(), df["longitude"].to_numpy())
    model = hdbscan.HDBSCAN(min_cluster_size=MIN_CLUSTER_SIZE, min_samples=MIN_SAMPLES,
                            core_dist_n_jobs=-1)
    t = time.time()
    model.fit(X)
    df = df.copy()
    df["cluster"] = model.labels_
    df["cluster_prob"] = model.probabilities_
    print(f"HDBSCAN on {len(df):,} points: {model.labels_.max() + 1} hotspots, "
          f"{(model.labels_ == -1).mean():.1%} noise, {time.time() - t:.0f}s")
    return df


if __name__ == "__main__":
    df = cluster(pd.read_parquet(DATA / "crimes_clean.parquet"))
    df.to_parquet(DATA / "crimes_clustered.parquet", index=False)
