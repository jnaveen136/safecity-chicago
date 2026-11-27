"""Step 4: XGBoost / LightGBM regressors for the safety score.

    python -m safecity.models

Two experiments:

A. ORIGINAL SETUP (reproduced for transparency) -> R2 ~ 0.957
   features: lat_grid, lon_grid, hour, community_area, category_encoded, is_night,
             is_rush, raw_crime_count, avg_cluster_prob ; random 80/20 split.
   This is circular: safety_score is computed FROM raw_crime_count and the
   cluster probabilities of the very same crimes, and the random split puts
   the same cell (at other hours) in both train and test.

B. HONEST FORECAST -> "how safe will this cell be at this hour next year?"
   - target: safety score of (cell, hour) in year Y, on a fixed scale
   - features: ONLY years before Y (last year's score, counts per category,
     hotspot strength, 3x3 neighbourhood danger, 2-years-ago score) + hour/location
   - HDBSCAN re-fit on training years only; later crimes are assigned to those
     hotspots with approximate_predict (no future information in the hotspots)
   - train on Y = 2023, 2024 ; test on Y = 2025 (never seen)
   - baselines: persistence (score_Y = score_{Y-1}) and the 2-year average
"""
import json

import hdbscan
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

from safecity.config import ARTIFACTS, CATEGORIES, DATA, NIGHT_HOURS, RUSH_HOURS
from safecity.hotspots import MIN_CLUSTER_SIZE, MIN_SAMPLES, to_metres
from safecity.risk import add_grid

SEED = 42
ORIGINAL_FEATURES = ["lat_grid", "lon_grid", "hour", "community_area", "category_encoded",
                     "is_night", "is_rush", "raw_crime_count", "avg_cluster_prob"]


def r2_mae(y, p):
    return {"R2": round(float(r2_score(y, p)), 4), "MAE": round(float(mean_absolute_error(y, p)), 4)}


def experiment_a(scores: pd.DataFrame) -> dict:
    d = scores.copy()
    d["category_encoded"] = d["dominant_category"].astype("category").cat.codes
    Xtr, Xte, ytr, yte = train_test_split(d[ORIGINAL_FEATURES], d["safety_score"], test_size=0.2,
                                          random_state=SEED)
    out = {}
    for name, m in [("XGBoost", XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.1, random_state=SEED)),
                    ("LightGBM", lgb.LGBMRegressor(n_estimators=300, learning_rate=0.1, random_state=SEED, verbose=-1))]:
        out[name] = r2_mae(yte, m.fit(Xtr, ytr).predict(Xte))
    no_leak = [f for f in ORIGINAL_FEATURES if f not in ("raw_crime_count", "avg_cluster_prob")]
    m = XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.1, random_state=SEED)
    out["XGBoost without target ingredients (still random split)"] = r2_mae(
        yte, m.fit(Xtr[no_leak], ytr).predict(Xte[no_leak]))
    return out


def yearly_cluster_probs(crimes: pd.DataFrame, fit_until: int) -> np.ndarray:
    """HDBSCAN fit on crimes up to `fit_until`; all crimes get probabilities w.r.t. it."""
    past = crimes["year"] <= fit_until
    X = to_metres(crimes["latitude"].to_numpy(), crimes["longitude"].to_numpy())
    model = hdbscan.HDBSCAN(min_cluster_size=MIN_CLUSTER_SIZE, min_samples=MIN_SAMPLES,
                            prediction_data=True, core_dist_n_jobs=-1).fit(X[past])
    prob = np.zeros(len(crimes))
    prob[past.to_numpy()] = model.probabilities_
    if (~past).any():
        _, p = hdbscan.approximate_predict(model, X[~past.to_numpy()])
        prob[~past.to_numpy()] = p
    return prob


def yearly_table(crimes: pd.DataFrame) -> pd.DataFrame:
    """(cell, hour, year) -> log_risk and per-category counts, on a COMPLETE grid
    (cells with no crime that year get 0, i.e. maximally safe)."""
    crimes = crimes.copy()
    crimes["contribution"] = crimes["severity"] * crimes["location_weight"] * crimes["cluster_prob"]
    keys = ["lat_grid", "lon_grid", "hour", "year"]
    agg = crimes.groupby(keys).agg(weighted_risk=("contribution", "sum"), count=("id", "size"),
                                   avg_cluster_prob=("cluster_prob", "mean"))
    cats = crimes.pivot_table(index=keys, columns="category", values="id", aggfunc="size", fill_value=0)
    agg = agg.join(cats.add_prefix("n_"))
    cells = crimes[["lat_grid", "lon_grid"]].drop_duplicates()
    years = sorted(crimes["year"].unique())
    full = cells.merge(pd.DataFrame({"hour": range(24)}), how="cross").merge(pd.DataFrame({"year": years}), how="cross")
    t = full.merge(agg.reset_index(), on=keys, how="left").fillna(0)
    t["log_risk"] = np.log1p(t["weighted_risk"])
    ca = crimes.groupby(["lat_grid", "lon_grid"])["community_area"].agg(
        lambda s: s.mode().iloc[0] if s.notna().any() else -1)
    return t.merge(ca.rename("community_area").reset_index(), on=["lat_grid", "lon_grid"])


def neighbour_mean(t: pd.DataFrame, col: str) -> pd.Series:
    """Mean of `col` over the 3x3 block of cells around each cell (same hour, year)."""
    parts = []
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            s = t[["lat_grid", "lon_grid", "hour", "year", col]].copy()
            s["lat_grid"] += di
            s["lon_grid"] += dj
            parts.append(s)
    nb = pd.concat(parts).groupby(["lat_grid", "lon_grid", "hour", "year"])[col].mean()
    return t.join(nb.rename("nb"), on=["lat_grid", "lon_grid", "hour", "year"])["nb"].fillna(0)


def experiment_b(crimes: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    crimes = crimes[crimes["year"] <= 2025].copy()            # 2026 is a partial year
    crimes["cluster_prob"] = yearly_cluster_probs(crimes, fit_until=2024)
    t = yearly_table(crimes)
    ref_max = t.loc[t.year <= 2024, "log_risk"].max()          # fixed scale from training years
    t["safety"] = 10 * (1 - (t["log_risk"] / ref_max).clip(0, 1))
    t["nb_log_risk"] = neighbour_mean(t, "log_risk")

    # previous-year features (shift by joining year+1)
    prev_cols = ["safety", "log_risk", "nb_log_risk", "count", "avg_cluster_prob"] + \
        [f"n_{c}" for c in CATEGORIES if f"n_{c}" in t]
    lag1 = t[["lat_grid", "lon_grid", "hour", "year"] + prev_cols].copy()
    lag1["year"] += 1
    lag2 = t[["lat_grid", "lon_grid", "hour", "year", "safety"]].rename(columns={"safety": "safety_lag2"})
    lag2["year"] += 2
    d = t[["lat_grid", "lon_grid", "hour", "year", "community_area", "safety"]].merge(
        lag1.add_suffix("_lag1").rename(columns={f"{k}_lag1": k for k in ["lat_grid", "lon_grid", "hour", "year"]}),
        on=["lat_grid", "lon_grid", "hour", "year"]).merge(lag2, on=["lat_grid", "lon_grid", "hour", "year"])
    d["is_night"] = d["hour"].isin(NIGHT_HOURS).astype(int)
    d["is_rush"] = d["hour"].isin(RUSH_HOURS).astype(int)
    features = [c for c in d.columns if c not in ("safety", "year")]

    train, test = d[d.year.isin([2023, 2024])], d[d.year == 2025]
    y_te = test["safety"].to_numpy()
    res = {"rows_train": len(train), "rows_test": len(test),
           "Persistence (last year's score)": r2_mae(y_te, test["safety_lag1"]),
           "2-year average": r2_mae(y_te, (test["safety_lag1"] + test["safety_lag2"]) / 2)}
    xgb = XGBRegressor(n_estimators=600, max_depth=6, learning_rate=0.05, subsample=0.8,
                       colsample_bytree=0.8, random_state=SEED, n_jobs=-1)
    lgbm = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=63, subsample=0.8,
                             subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1)
    px = xgb.fit(train[features], train["safety"]).predict(test[features])
    pl = lgbm.fit(train[features], train["safety"]).predict(test[features])
    res["XGBoost"] = r2_mae(y_te, px)
    res["LightGBM"] = r2_mae(y_te, pl)
    res["XGBoost + LightGBM average"] = r2_mae(y_te, (px + pl) / 2)
    imp = pd.Series(xgb.feature_importances_, index=features).sort_values(ascending=False)
    res["top_features_xgb"] = imp.head(8).round(3).to_dict()
    xgb.save_model(ARTIFACTS / "xgb_safety_forecast.json")
    lgbm.booster_.save_model(str(ARTIFACTS / "lgbm_safety_forecast.txt"))
    return res, test.assign(pred=(px + pl) / 2)


if __name__ == "__main__":
    ARTIFACTS.mkdir(exist_ok=True)
    scores = pd.read_csv(ARTIFACTS / "risk_scores.csv")
    crimes = add_grid(pd.read_parquet(DATA / "crimes_clustered.parquet"))
    a = experiment_a(scores)
    print("A. original (leaky) setup:", json.dumps(a, indent=1))
    b, preds = experiment_b(crimes)
    print("B. honest next-year forecast:", json.dumps(b, indent=1))
    (ARTIFACTS / "model_results.json").write_text(json.dumps({"A_original_setup": a, "B_forecast_2025": b}, indent=2))
