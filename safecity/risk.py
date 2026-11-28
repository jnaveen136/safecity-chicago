"""Step 3: the 0-10 safety score per grid cell and hour.

    python -m safecity.risk

For every 0.005-degree cell (~500 m) and hour of day:
    weighted_risk = sum over crimes of  severity(category) x location_weight x cluster_prob
    log_risk      = log(1 + weighted_risk)            # compress the long tail
    danger        = log_risk / max(log_risk)           # 0..1
    safety_score  = 10 x (1 - danger)                  # 10 = safest

Outputs (committed, small):
  artifacts/risk_scores.csv     one row per (cell, hour) with the score and its ingredients
  artifacts/grid_risk.npz       per-category risk tensor [hour, category, lat, lon] used by the
                                API to recompute danger with the user's own category weights
  artifacts/hourly_maps/*.json  heatmap points for the frontend
                                (python -m safecity.risk --maps-only rebuilds them from the two files above)
"""
import json

import numpy as np
import pandas as pd

from safecity.config import (ARTIFACTS, CATEGORIES, DATA, GRID, LAT_MAX, LAT_MIN, LON_MAX,
                             LON_MIN, NIGHT_HOURS, RUSH_HOURS, SEVERITY, lat_grid, lon_grid)

N_LAT = int(np.ceil((LAT_MAX - LAT_MIN) / GRID))
N_LON = int(np.ceil((LON_MAX - LON_MIN) / GRID))


def add_grid(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["lat_grid"] = lat_grid(df["latitude"])
    df["lon_grid"] = lon_grid(df["longitude"])
    df["contribution"] = df["severity"] * df["location_weight"] * df["cluster_prob"]
    return df


def score_table(df: pd.DataFrame, max_log_risk: float | None = None) -> pd.DataFrame:
    """Aggregate crimes to (cell, hour) and compute the 0-10 safety score.

    `max_log_risk` lets a later period be scored on the SAME scale as the
    reference period (needed for the forecasting experiment)."""
    keys = ["lat_grid", "lon_grid", "hour"]
    g = df.groupby(keys)
    out = pd.DataFrame({
        "raw_crime_count": g.size(),
        "weighted_risk": g["contribution"].sum(),
        "avg_cluster_prob": g["cluster_prob"].mean(),
        "dominant_category": g["category"].agg(lambda s: s.value_counts().index[0]),
        "community_area": g["community_area"].agg(lambda s: s.mode().iloc[0] if s.notna().any() else -1),
    }).reset_index()
    out["log_risk"] = np.log1p(out["weighted_risk"])
    m = out["log_risk"].max() if max_log_risk is None else max_log_risk
    out["danger_score"] = (out["log_risk"] / m).clip(0, 1)
    out["safety_score"] = (10 * (1 - out["danger_score"])).round(2)
    out["is_night"] = out["hour"].isin(NIGHT_HOURS).astype(int)
    out["is_rush"] = out["hour"].isin(RUSH_HOURS).astype(int)
    return out


def category_tensor(df: pd.DataFrame) -> np.ndarray:
    """risk[hour, category, lat, lon] = sum of location_weight x cluster_prob (no severity:
    the API multiplies by the user's own category weights)."""
    t = np.zeros((24, len(CATEGORIES), N_LAT, N_LON), np.float32)
    c = df["category"].map({k: i for i, k in enumerate(CATEGORIES)}).to_numpy()
    ok = (df["lat_grid"].between(0, N_LAT - 1) & df["lon_grid"].between(0, N_LON - 1)).to_numpy()
    np.add.at(t, (df["hour"].to_numpy()[ok], c[ok], df["lat_grid"].to_numpy()[ok],
                  df["lon_grid"].to_numpy()[ok]), (df["location_weight"] * df["cluster_prob"]).to_numpy()[ok])
    return t


def write_maps(scores: pd.DataFrame, tensor: np.ndarray) -> None:
    write_combined_maps(scores)
    write_category_maps(tensor)


def _centre(g, origin):
    return round(origin + (g + 0.5) * GRID, 4)


def write_combined_maps(scores: pd.DataFrame) -> None:
    """Heatmap points per hour from the score table (already on one city-wide scale)."""
    out = ARTIFACTS / "hourly_maps" / "combined"
    out.mkdir(parents=True, exist_ok=True)
    for hour in range(24):
        h = scores[scores.hour == hour]
        pts = [{"lat": _centre(a, LAT_MIN), "lon": _centre(b, LON_MIN), "score": float(s), "cat": c}
               for a, b, s, c in zip(h.lat_grid, h.lon_grid, h.safety_score, h.dominant_category)]
        (out / f"hour_{hour:02d}.json").write_text(json.dumps(pts))


def write_category_maps(tensor: np.ndarray) -> None:
    """Danger (0..1) per category and hour.

    Each category is normalised by its maximum over ALL 24 hours (not per hour),
    so the hour slider is meaningful: at 4 am a category's map is genuinely
    paler than at 10 pm. (Normalising per hour made every hour's worst cell
    look equally red.)"""
    for ci, cat in enumerate(CATEGORIES):
        r_all = np.log1p(tensor[:, ci] * SEVERITY[cat])          # [hour, lat, lon]
        r_all = r_all / max(float(r_all.max()), 1e-9)
        out = ARTIFACTS / "hourly_maps" / cat
        out.mkdir(parents=True, exist_ok=True)
        for hour in range(24):
            r = r_all[hour]
            ii, jj = np.nonzero(r > 0)
            (out / f"hour_{hour:02d}.json").write_text(json.dumps(
                [{"lat": _centre(a, LAT_MIN), "lon": _centre(b, LON_MIN), "danger": round(float(r[a, b]), 3)}
                 for a, b in zip(ii, jj)]))


if __name__ == "__main__":
    import sys
    if "--maps-only" in sys.argv:          # rebuild the heatmap JSON from the committed artifacts
        write_maps(pd.read_csv(ARTIFACTS / "risk_scores.csv"), np.load(ARTIFACTS / "grid_risk.npz")["risk"])
        print("heatmaps rewritten")
        sys.exit()
    ARTIFACTS.mkdir(exist_ok=True)
    crimes = add_grid(pd.read_parquet(DATA / "crimes_clustered.parquet"))
    scores = score_table(crimes)
    scores.to_csv(ARTIFACTS / "risk_scores.csv", index=False)
    tensor = category_tensor(crimes)
    np.savez_compressed(ARTIFACTS / "grid_risk.npz", risk=tensor, categories=np.array(CATEGORIES),
                        lat_min=LAT_MIN, lon_min=LON_MIN, grid=GRID)
    write_maps(scores, tensor)
    print(f"{len(scores):,} cell-hours; safety mean {scores.safety_score.mean():.2f}; "
          f"night mean {scores[scores.is_night == 1].safety_score.mean():.2f}, "
          f"day mean {scores[scores.is_night == 0].safety_score.mean():.2f}")
