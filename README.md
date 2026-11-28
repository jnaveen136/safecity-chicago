# SafeCity Chicago: a crime-aware urban safety platform

SafeCity turns **1.08 million Chicago crime reports (Jan 2022 – May 2026)** into three tools:

1. **A safety map:** a 0–10 safety score for every ~500 m cell of the city, for each hour of the day, built on **HDBSCAN** crime hotspots.
2. **Safe walking routes:** **Dijkstra** shortest paths on the **1,060,708-edge** OpenStreetMap walking network (**OSMnx**). Each street's cost rises with the danger around it, weighted by the crime types the user cares about.
3. **Where to live:** a neighbourhood recommender that blends the safety scores with socioeconomic data for Chicago's 77 community areas, as a constrained multi-criteria optimisation.

The models are **XGBoost and LightGBM** regressors. The app is a **FastAPI** backend and a **React + Leaflet** frontend.

<p align="center"><img src="docs/hotspot_map.png" width="760" alt="Hotspot map at 22:00"></p>

> Original repository: [santhoshoff19-coder/SafeCity](https://github.com/santhoshoff19-coder/SafeCity). It held the deployed API, while the notebooks and frontend were excluded by `.gitignore`. This version rebuilds the full pipeline as reproducible code, verified against the original data outputs. See [What changed](#what-changed-from-the-original).

## Pipeline

```
Chicago data portal ─► safecity.data ──► safecity.hotspots ──► safecity.risk ─────► safecity.models
  (1.08M crimes)        clean, taxonomy    HDBSCAN (211          0–10 score per        XGBoost / LightGBM
                        severity, place    hotspots)             cell × hour           (+ leakage check)
                        weights                                       │
OpenStreetMap ─────► safecity.graph ─────────────────────────────────┼─► backend (FastAPI) ─► frontend (React)
  (OSMnx walk net)    1.06M edges → arrays                            │     /heatmap /safety
Census indicators ─► safecity.neighbourhoods ─────────────────────────┘     /route /forecast /neighbourhood
```

| Step | What it does |
|---|---|
| `safecity/data.py` | Downloads every record since 2022 (paged; the original `$limit=600000` cut the download short), keeps geolocated records inside Chicago, maps 31 crime types to 6 categories with severities (violent / sexual 1.0, weapons 0.8, property 0.4, drugs 0.3, other 0.1), and weights each place type by how much it affects a pedestrian (street 1.0 … inside a residence 0.2) |
| `safecity/hotspots.py` | **HDBSCAN** on all 1.08M points (in metres): **211 hotspots**, 34% of crimes are isolated "noise". Each crime gets a membership probability |
| `safecity/risk.py` | For each cell × hour: `risk = Σ severity × place weight × hotspot probability`; `safety = 10 × (1 − log(1+risk) / max)`. Writes the score table, a per-category risk tensor and the heatmap JSON |
| `safecity/models.py` | XGBoost / LightGBM: (A) the original setup reproduced, (B) an honest next-year forecast (below), then the same models refit on 2023–25 to forecast **2026** for every cell × hour (`artifacts/forecast_2026.csv`, served by `/forecast` and the "2026 forecast" map layer) |
| `safecity/graph.py` | OSMnx walking network → compact NumPy arrays (10 MB) for routing |
| `safecity/routing.py` | `edge cost = length × (1 + 5 × danger)`; danger is recomputed from the user's crime-type weights, smoothed over neighbouring cells; SciPy Dijkstra for the safest and shortest routes |
| `safecity/neighbourhoods.py` | Community-area table and the recommender: maximise Σ wᵢ · criterionᵢ subject to the rent budget |

## Results

### Safety-score models (`artifacts/model_results.json`)

| Experiment | Model | R² |
|---|---|---|
| **A. Original setup**: features include `raw_crime_count` and `avg_cluster_prob`, random 80/20 split | XGBoost / LightGBM | 0.976 (0.957 on the original files) |
| A, with those two features removed (still a random split) | XGBoost | 0.763 |
| **B. Honest forecast**: predict each cell-hour's 2025 score from 2022–2024 only (hotspots re-fit on past years; trained on 2023 + 2024 targets) | Persistence (last year's score) | 0.605 |
| | 2-year average | 0.690 |
| | XGBoost | 0.734 |
| | LightGBM | 0.735 |
| | **XGBoost + LightGBM** | **0.736** |

The safety score is *computed from* the crime count and the hotspot probabilities. A model given those columns is reconstructing a formula, not predicting anything, so experiment A's R² measures formula fit. Experiment B is the useful question, "how safe will this block be at 10 pm next year?". There the XGBoost + LightGBM ensemble reaches R² 0.736, against 0.605 for persistence (11.4% lower MAE) and 0.690 for the 2-year average. Against that second baseline the MAE gain is small (0.456 vs 0.462): the improvement is mostly fewer large errors (2.6% of cell-hours off by more than 2 points, vs 4.0%). Experiment B was re-run in November 2026 on a fresh download of 2022–2025 (989,150 records); the old code gives R² 0.7297 on it, so the training fix is worth +0.006 R².

The evaluated configuration is then refit on 2023–2025 and forecasts 2026 for all 61,536 cell-hours. The forecast is precomputed (batch inference), so the API needs no ML libraries at runtime.

### Routing
- Loop → Hyde Park at 22:00 (default weights): the safest route is **13.0 km with average safety 8.3/10**; the shortest is **11.3 km at 5.8/10**. That's a 15.7% detour.
- The graph has 314,695 nodes and **1,060,708 edges**. The API starts in ~1 s using ~160 MB RAM (the NetworkX graph used 5.8 GB), and a route takes ~0.5 s.

## Run it

```bash
pip install -r requirements.txt
# 1) data (or download the original Data/ folder and use --from-csv)
python -m safecity.data
python -m safecity.hotspots
python -m safecity.risk
python -m safecity.models
python -m safecity.graph --download        # OSMnx; ~1M edges
python -m safecity.neighbourhoods          # needs Data/chicago_socioeconomic.csv
pytest -q                                  # checks on the committed artifacts and the API

cd backend && uvicorn main:app --reload    # http://localhost:8000/docs
cd frontend && npm install && npm run dev  # http://localhost:5173 (VITE_API_URL to point elsewhere)
```

`artifacts/` holds everything the API needs (risk table, risk tensor, heatmaps, graph arrays, neighbourhoods), so the backend runs without the 1.5 GB raw data.

## API

| Endpoint | Returns |
|---|---|
| `GET /heatmap?hour=22&category=combined\|forecast\|violent\|…` | Map points (score or danger) for that hour |
| `GET /safety?lat=..&lon=..&hour=..` | Safety score of that cell-hour (422 outside Chicago) |
| `GET /forecast?lat=..&lon=..&hour=..` | XGBoost + LightGBM forecast for 2026, plus the 2025 score |
| `GET /route?start=..&end=..&hour=..&violent=..` | Safest and shortest walking routes with stats (422 if an end is > 1 km from any walkable street) |
| `GET /neighbourhood?min_rent=..&max_rent=..&safety_w=..` | Top-5 community areas |

## What changed from the original

| Original | Problem | Now |
|---|---|---|
| Notebooks and `frontend/src` excluded by `.gitignore` (`*.ipynb`, `src/`, `*.csv`, `*.json`) | The ML pipeline and UI weren't in the repository | `safecity/` pipeline package, React app, small artifacts committed |
| `data_pull.py` with `$limit=600000` | Silently truncated 1.08M records | Paged download |
| Models trained on `raw_crime_count` and `avg_cluster_prob` with a random split | Circular: the target is computed from those inputs (R² 0.957) | Leakage documented and reproduced; honest temporal forecast added |
| `/route` copied the whole 1M-edge graph per request (`G.copy()`) | Seconds per request and ~6 GB RAM; needed "lazy loading" on Render | NumPy arrays + SciPy Dijkstra: 160 MB, ~0.5 s |
| Crime-type sliders (`violent`, `sexual`, …) accepted but never used | Routes ignored user preferences | Per-category risk tensor; danger recomputed per request |
| Route stats read the first parallel edge | Could report the wrong street's length/danger | Stats use the edge Dijkstra actually used; safety is length-weighted |
| Per-request DataFrame filter for `/safety` | Slow | Dictionary lookup |
| Nominatim without caching, rate limit or city bounds | Policy violations; "Union Station" could resolve outside Chicago | Cached, ≤ 1 request/s, bounded to Chicago; `lat,lon` input also accepted |
| Errors returned HTTP 200 `{"error": ...}`; CORS `*` with credentials | Clients can't detect failures; browsers reject that CORS combination | Proper 404/422 `HTTPException`s; credentials off |
| Neighbourhood lifestyle columns | Undocumented | Documented as proxies of census indicators (income → rent, hardship → nightlife/walkability, poverty → family) |

### Later fixes (November 2026)

| Problem | Fix |
|---|---|
| The forecast's 2-years-ago feature was an inner join, so every 2023 row was dropped (2021 isn't in the data) and the model was trained on 2024 only (`rows_train` equalled `rows_test`) | Left join: 2023 rows keep a missing lag-2 value, which the trees handle. Train rows 61,536 → 123,072; R² 0.730 → 0.736 |
| The XGBoost/LightGBM models weren't used by the app | 2026 forecast for every cell × hour, served by `/forecast` and a map layer |
| `/safety` returned 10 ("safest") for points outside Chicago; route ends far from the graph were silently snapped | 422 outside the city's bounding box, or when a route end is > 1 km from a walkable street |
| Per-crime-type heatmaps were rescaled every hour, so each hour's worst cell was fully red | One scale over all 24 hours per category |
