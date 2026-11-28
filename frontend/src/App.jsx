import { useState } from "react";
import { MapContainer, TileLayer } from "react-leaflet";
import HeatmapLayer from "./components/HeatmapLayer.jsx";
import RoutePanel, { RouteLayer } from "./components/RoutePanel.jsx";
import NeighbourhoodPanel from "./components/NeighbourhoodPanel.jsx";

const CHICAGO = [41.85, -87.68];
const TABS = { heatmap: "Hotspot map", route: "Safe route", neighbourhood: "Where to live" };

export default function App() {
  const [tab, setTab] = useState("heatmap");
  const [hour, setHour] = useState(22);
  const [category, setCategory] = useState("combined");
  const [route, setRoute] = useState(null);

  return (
    <div className="app">
      <aside className="panel">
        <h1>SafeCity Chicago</h1>
        <p className="muted">1.08M crimes (2022–2026) · HDBSCAN hotspots · 0–10 safety score</p>
        <nav className="tabs">
          {Object.entries(TABS).map(([k, label]) => (
            <button key={k} className={tab === k ? "active" : ""} onClick={() => setTab(k)}>{label}</button>
          ))}
        </nav>

        <label>Hour of day: <b>{String(hour).padStart(2, "0")}:00</b>
          <input type="range" min="0" max="23" value={hour} onChange={(e) => setHour(+e.target.value)} />
        </label>

        {tab === "heatmap" && (
          <label>Crime type
            <select value={category} onChange={(e) => setCategory(e.target.value)}>
              {["combined", "violent", "sexual", "weapons", "property", "drugs", "other"].map((c) => (
                <option key={c} value={c}>{c}</option>
              ))}
              <option value="forecast">2026 forecast (XGBoost + LightGBM)</option>
            </select>
            {category === "forecast" && (
              <p className="muted">Predicted next-year score per cell-hour from 2022–2025 data only
                (test R² 0.73 on 2025 vs 0.61 for "same as last year").</p>
            )}
            <p className="muted">Green = safe (score 10), red = dangerous (score 0). Each dot is a ~500 m cell.</p>
          </label>
        )}
        {tab === "route" && <RoutePanel hour={hour} onRoute={setRoute} />}
        {tab === "neighbourhood" && <NeighbourhoodPanel />}
      </aside>

      <MapContainer center={CHICAGO} zoom={11} className="map" preferCanvas>
        <TileLayer attribution="&copy; OpenStreetMap contributors"
                   url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png" />
        {tab === "heatmap" && <HeatmapLayer hour={hour} category={category} />}
        {tab === "route" && route && <RouteLayer route={route} />}
      </MapContainer>
    </div>
  );
}
