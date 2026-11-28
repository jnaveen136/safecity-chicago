"""Fast checks on the committed artifacts (no raw data needed).  Run: pytest -q"""
import numpy as np
import pandas as pd
import pytest

from safecity.config import ARTIFACTS
from safecity.neighbourhoods import recommend
from safecity.routing import Router


@pytest.fixture(scope="module")
def router():
    return Router()


def test_safety_score_formula():
    r = pd.read_csv(ARTIFACTS / "risk_scores.csv")
    assert np.allclose(r.log_risk, np.log1p(r.weighted_risk))
    assert np.allclose(r.safety_score, (10 * (1 - r.log_risk / r.log_risk.max())).round(2), atol=0.011)
    assert r.safety_score.between(0, 10).all()


def test_graph_size(router):
    assert len(router.u) > 1_000_000            # "1M-edge graph"


def test_safest_route_is_safer_but_longer(router):
    res = router.route(41.8781, -87.6298, 41.7943, -87.5907, hour=22)
    s, t = res["safest"]["stats"], res["shortest"]["stats"]
    assert s["avg_safety"] >= t["avg_safety"]
    assert s["length_km"] >= t["length_km"]


def test_category_weights_change_danger(router):
    a = router.edge_danger(22, {"violent": 10, "property": 0})
    b = router.edge_danger(22, {"violent": 0, "property": 10})
    assert not np.allclose(a, b)


def test_recommender_respects_budget():
    n = pd.read_csv(ARTIFACTS / "neighbourhood_data.csv")
    top = recommend(n, 900, 1300, {"safety": 10, "affordability": 5})
    assert len(top) and top.estimated_rent.between(900, 1300).all()
    assert top.score.is_monotonic_decreasing


def test_category_heatmaps_share_one_scale_across_hours():
    import json
    peaks = [max((p["danger"] for p in json.loads(
        (ARTIFACTS / "hourly_maps" / "violent" / f"hour_{h:02d}.json").read_text())), default=0)
        for h in range(24)]
    assert max(peaks) == 1.0            # the worst cell-hour of the whole day is 1
    assert min(peaks) < 0.9             # quiet hours are genuinely paler, not re-scaled to 1


def test_forecast_artifact_complete_and_in_range():
    fc = pd.read_csv(ARTIFACTS / "forecast_2026.csv")
    assert len(fc) % 24 == 0 and fc.hour.nunique() == 24          # every cell x 24 hours
    assert not fc[["lat_grid", "lon_grid", "hour"]].duplicated().any()
    assert fc.forecast_2026.between(0, 10).all()
