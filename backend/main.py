"""SafeCity Chicago API.

    cd backend && uvicorn main:app --reload        (needs ../artifacts, built by the pipeline)

Endpoints
  GET /heatmap?hour=22&category=combined|forecast|violent|sexual|weapons|property|drugs|other
  GET /safety?lat=..&lon=..&hour=..           safety score of the grid cell at that hour
  GET /route?start=..&end=..&hour=..&violent=..&sexual=..&weapons=..&property=..&drugs=..
  GET /forecast?lat=..&lon=..&hour=..        ML (XGBoost + LightGBM) forecast of the 2026 score
  GET /neighbourhood?min_rent=..&max_rent=..&safety_w=..&affordability_w=..&nightlife_w=..
                    &family_w=..&walkability_w=..
"""
import json
import sys
import threading
import time
from functools import lru_cache
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from safecity.config import (ARTIFACTS, CATEGORIES, GRID, LAT_MAX, LAT_MIN,  # noqa: E402
                             LON_MAX, LON_MIN, lat_grid, lon_grid)
from safecity.neighbourhoods import recommend  # noqa: E402
from safecity.routing import Router  # noqa: E402

app = FastAPI(title="SafeCity Chicago API", version="2.0")
# Public, read-only API: any origin may call it, no cookies -> credentials off
# (browsers reject allow_origins="*" combined with allow_credentials=True).
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"], allow_headers=["*"])

print("Loading artifacts...")
risk = pd.read_csv(ARTIFACTS / "risk_scores.csv")
RISK = {(r.lat_grid, r.lon_grid, r.hour): (r.safety_score, r.dominant_category, r.avg_cluster_prob)
        for r in risk.itertuples()}                                   # O(1) lookups instead of a DataFrame filter
NEIGH = pd.read_csv(ARTIFACTS / "neighbourhood_data.csv")
# Next-year forecast from the XGBoost + LightGBM ensemble (precomputed by safecity.models)
fc = pd.read_csv(ARTIFACTS / "forecast_2026.csv")
FORECAST = {(r.lat_grid, r.lon_grid, r.hour): (r.forecast_2026, r.safety_2025) for r in fc.itertuples()}
FORECAST_MAP = {h: [{"lat": round(LAT_MIN + (a + 0.5) * GRID, 4), "lon": round(LON_MIN + (b + 0.5) * GRID, 4),
                     "score": float(f)} for a, b, f in zip(g.lat_grid, g.lon_grid, g.forecast_2026)]
                for h, g in fc.groupby("hour")}
ROUTER = Router()
print("API ready.")


MAX_SNAP_M = 1000   # a route end farther than this from any walkable street is rejected


def _in_chicago(lat: float, lon: float, what: str = "point") -> None:
    if not (LAT_MIN <= lat <= LAT_MAX and LON_MIN <= lon <= LON_MAX):
        raise HTTPException(422, f"{what} ({lat:.4f}, {lon:.4f}) is outside Chicago "
                                 f"(lat {LAT_MIN}..{LAT_MAX}, lon {LON_MIN}..{LON_MAX})")


def _hour(hour: int) -> int:
    if not 0 <= hour <= 23:
        raise HTTPException(422, "hour must be 0..23")
    return hour


# ---------------------------------------------------------------- geocoding
_geo_lock, _last_call = threading.Lock(), [0.0]


@lru_cache(maxsize=2048)
def geocode(address: str) -> tuple[float, float] | None:
    """Nominatim (OpenStreetMap) geocoder: cached, <= 1 request/s (their usage policy),
    restricted to the Chicago bounding box so "Union Station" means Chicago's."""
    from geopy.geocoders import Nominatim
    with _geo_lock:
        wait = 1.0 - (time.time() - _last_call[0])
        if wait > 0:
            time.sleep(wait)
        _last_call[0] = time.time()
        loc = Nominatim(user_agent="safecity-chicago-demo", timeout=10).geocode(
            address, viewbox=[(LAT_MIN, LON_MIN), (LAT_MAX, LON_MAX)], bounded=True)
    return (loc.latitude, loc.longitude) if loc else None


def parse_place(text: str) -> tuple[float, float]:
    """Accept "lat,lon" directly (no geocoding needed) or an address."""
    try:
        lat, lon = (float(x) for x in text.split(","))
    except ValueError:
        pass
    else:
        _in_chicago(lat, lon, f"'{text}'")
        return lat, lon
    pt = geocode(text.strip())
    if pt is None:
        raise HTTPException(404, f"Could not find '{text}' in Chicago")
    return pt


# ---------------------------------------------------------------- endpoints
@app.get("/")
def root():
    return {"status": "SafeCity API running", "graph_edges": int(len(ROUTER.u)), "cells": len(risk)}


@app.get("/heatmap")
def heatmap(hour: int = 22, category: str = "combined"):
    if category not in ["combined", "forecast", *CATEGORIES]:
        raise HTTPException(422, f"category must be one of combined, forecast, {', '.join(CATEGORIES)}")
    if category == "forecast":
        return {"hour": hour, "category": category, "data": FORECAST_MAP.get(_hour(hour), [])}
    path = ARTIFACTS / "hourly_maps" / category / f"hour_{_hour(hour):02d}.json"
    return {"hour": hour, "category": category, "data": json.loads(path.read_text())}


@app.get("/safety")
def safety(lat: float, lon: float, hour: int = 22):
    _in_chicago(lat, lon)              # otherwise a point in New York would come back as "10 = safest"
    key = (int(lat_grid(pd.Series([lat]))[0]), int(lon_grid(pd.Series([lon]))[0]), _hour(hour))
    score, cat, prob = RISK.get(key, (10.0, "none", 0.0))           # no recorded crime -> safest
    return {"lat": lat, "lon": lon, "hour": hour, "safety_score": score,
            "dominant_category": cat, "cluster_confidence": round(float(prob), 3)}


@app.get("/forecast")
def forecast(lat: float, lon: float, hour: int = 22):
    """Next-year (2026) safety predicted by the XGBoost + LightGBM ensemble, trained on
    past years only (test R2 0.736 on 2025). Scores are on the yearly scale used for training."""
    _in_chicago(lat, lon)
    key = (int(lat_grid(pd.Series([lat]))[0]), int(lon_grid(pd.Series([lon]))[0]), _hour(hour))
    pred, last = FORECAST.get(key, (10.0, 10.0))
    return {"lat": lat, "lon": lon, "hour": hour, "forecast_2026": float(pred), "safety_2025": float(last),
            "model": "XGBoost + LightGBM average"}


@app.get("/route")
def route(start: str, end: str, hour: int = 22,
          violent: float = Query(10, ge=0, le=10), sexual: float = Query(8, ge=0, le=10),
          weapons: float = Query(7, ge=0, le=10), property: float = Query(5, ge=0, le=10),
          drugs: float = Query(3, ge=0, le=10), other: float = Query(1, ge=0, le=10)):
    s, e = parse_place(start), parse_place(end)
    weights = {"violent": violent, "sexual": sexual, "weapons": weapons,
               "property": property, "drugs": drugs, "other": other}
    result = ROUTER.route(*s, *e, hour=_hour(hour), weights=weights)
    for label, d in zip(("start", "end"), result["snap_distance_m"]):
        if d > MAX_SNAP_M:              # e.g. a point in the lake or a suburb outside the city graph
            raise HTTPException(422, f"The {label} is {d} m from the nearest walkable street in Chicago")
    if not result["safest"]["coords"]:
        raise HTTPException(404, "No walking route between these points")
    return {"start": {"lat": s[0], "lon": s[1]}, "end": {"lat": e[0], "lon": e[1]}, **result}


@app.get("/neighbourhood")
def neighbourhood(min_rent: float = 800, max_rent: float = 2000, safety_w: float = 10,
                  affordability_w: float = 5, nightlife_w: float = 3, family_w: float = 3,
                  walkability_w: float = 3):
    if min_rent > max_rent:
        raise HTTPException(422, "min_rent must be <= max_rent")
    top = recommend(NEIGH, min_rent, max_rent, {"safety": safety_w, "affordability": affordability_w,
                                                "nightlife": nightlife_w, "family": family_w,
                                                "walkability": walkability_w})
    if top.empty:
        raise HTTPException(404, "No neighbourhoods in that rent range")
    cols = ["name", "estimated_rent", "avg_night_safety", "avg_day_safety", "walkability",
            "nightlife", "family_friendly", "score"]
    return {"results": top[cols].to_dict(orient="records")}
