"""API checks with FastAPI's TestClient (artifacts only; no geocoding calls)."""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))


@pytest.fixture(scope="module")
def client():
    import main
    return TestClient(main.app)


def test_safety_inside_chicago(client):
    r = client.get("/safety", params={"lat": 41.8781, "lon": -87.6298, "hour": 22})
    assert r.status_code == 200 and 0 <= r.json()["safety_score"] <= 10


def test_safety_outside_chicago_is_rejected(client):
    r = client.get("/safety", params={"lat": 40.7128, "lon": -74.0060, "hour": 22})   # New York
    assert r.status_code == 422


def test_route_outside_chicago_is_rejected(client):
    r = client.get("/route", params={"start": "40.7128,-74.0060", "end": "41.7943,-87.5907"})
    assert r.status_code == 422


def test_route_far_from_streets_is_rejected(client):
    # inside the bounding box but ~10 km out in Lake Michigan
    r = client.get("/route", params={"start": "41.90,-87.52", "end": "41.7943,-87.5907"})
    assert r.status_code == 422 and "walkable street" in r.json()["detail"]


def test_route_ok(client):
    r = client.get("/route", params={"start": "41.8781,-87.6298", "end": "41.7943,-87.5907", "hour": 22})
    assert r.status_code == 200 and r.json()["detour_pct"] >= 0


def test_forecast_endpoint(client):
    r = client.get("/forecast", params={"lat": 41.8781, "lon": -87.6298, "hour": 22})
    assert r.status_code == 200 and 0 <= r.json()["forecast_2026"] <= 10
    assert client.get("/heatmap", params={"hour": 22, "category": "forecast"}).json()["data"]
