"""Step 5: neighbourhood table for the recommender (77 Chicago community areas).

    python -m safecity.neighbourhoods

Safety columns come from the ML risk scores; the others from the City of
Chicago "Census Data - Selected socioeconomic indicators" (2008-2012 ACS).
Rent / walkability / nightlife / family-friendliness are NOT measured data:
they are documented linear proxies of those indicators (a real product would
use Zillow rents, Walk Score and business-licence counts instead).
"""
import numpy as np
import pandas as pd

from safecity.config import ARTIFACTS, DATA, NIGHT_HOURS


def rescale(x: pd.Series, lo: float, hi: float, invert: bool = False) -> pd.Series:
    z = (x - x.min()) / (x.max() - x.min())
    return lo + (1 - z if invert else z) * (hi - lo)


def build(scores: pd.DataFrame, socio: pd.DataFrame) -> pd.DataFrame:
    s = scores[scores["community_area"] > 0].copy()
    s["period"] = np.where(s["hour"].isin(NIGHT_HOURS), "night", "day")
    by = s.groupby(["community_area", "period"])["safety_score"].mean().unstack()
    cell = s.groupby(["community_area", "lat_grid", "lon_grid"])["safety_score"].mean()
    safety = pd.DataFrame({
        "avg_night_safety": by["night"], "avg_day_safety": by["day"],
        "worst_zone_safety": cell.groupby("community_area").min(),
        "crime_diversity": s.groupby("community_area")["dominant_category"].nunique(),
    }).round(2)

    socio = socio.dropna(subset=["ca"]).rename(columns={
        "ca": "community_area", "community_area_name": "name", "per_capita_income_": "per_capita_income",
        "percent_households_below_poverty": "poverty_pct"})
    socio["name"] = socio["name"].str.upper()
    d = socio[["community_area", "name", "per_capita_income", "hardship_index", "poverty_pct"]].merge(
        safety, left_on="community_area", right_index=True, how="left")
    d["estimated_rent"] = rescale(d["per_capita_income"], 800, 3000).round(0)            # $/month proxy
    d["nightlife"] = rescale(d["hardship_index"], 2.2, 9.9, invert=True).round(1)
    d["family_friendly"] = rescale(d["poverty_pct"], 4.4, 9.7, invert=True).round(1)
    d["walkability"] = rescale(d["hardship_index"], 5.6, 12.0, invert=True).clip(upper=10).round(1)
    return d


def recommend(neigh: pd.DataFrame, min_rent: float, max_rent: float, weights: dict, k: int = 5) -> pd.DataFrame:
    """Constrained multi-criteria optimisation.

    maximise  sum_i w_i * normalised_criterion_i(area)   over areas with min_rent <= rent <= max_rent
    Each criterion is min-max normalised to 0..1 inside the feasible set so the
    weights, not the units, decide the trade-off. Returns the top-k areas.
    """
    d = neigh[(neigh["estimated_rent"] >= min_rent) & (neigh["estimated_rent"] <= max_rent)].copy()
    if d.empty:
        return d
    crit = {"safety": d["avg_night_safety"], "affordability": -d["estimated_rent"],
            "nightlife": d["nightlife"], "family": d["family_friendly"], "walkability": d["walkability"]}
    total = sum(weights.values()) or 1.0
    score = 0
    for name, col in crit.items():
        rng = col.max() - col.min()
        score = score + weights.get(name, 0) * ((col - col.min()) / rng if rng else 0 * col)
    d["score"] = (10 * score / total).round(2)
    return d.nlargest(k, "score")


if __name__ == "__main__":
    scores = pd.read_csv(ARTIFACTS / "risk_scores.csv")
    socio = pd.read_csv(DATA / "chicago_socioeconomic.csv")
    neigh = build(scores, socio)
    neigh.to_csv(ARTIFACTS / "neighbourhood_data.csv", index=False)
    print(f"{len(neigh)} community areas -> artifacts/neighbourhood_data.csv")
    print(recommend(neigh, 800, 2000, {"safety": 10, "affordability": 5, "nightlife": 3, "family": 3,
                                       "walkability": 3})[["name", "estimated_rent", "avg_night_safety", "score"]])
