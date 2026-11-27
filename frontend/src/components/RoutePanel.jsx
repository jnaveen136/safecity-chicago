import { useEffect, useState } from "react";
import { Polyline, CircleMarker, Tooltip, useMap } from "react-leaflet";
import { api } from "../api.js";

const CATS = ["violent", "sexual", "weapons", "property", "drugs"];
const DEFAULTS = { violent: 10, sexual: 8, weapons: 7, property: 5, drugs: 3 };

export default function RoutePanel({ hour, onRoute }) {
  const [start, setStart] = useState("Union Station, Chicago");
  const [end, setEnd] = useState("Wrigley Field, Chicago");
  const [weights, setWeights] = useState(DEFAULTS);
  const [result, setResult] = useState(null);
  const [status, setStatus] = useState("");

  async function go(e) {
    e.preventDefault();
    setStatus("Finding routes…");
    try {
      const r = await api("/route", { start, end, hour, ...weights });
      setResult(r); onRoute(r); setStatus("");
    } catch (err) { setStatus(err.message); setResult(null); onRoute(null); }
  }

  return (
    <form onSubmit={go}>
      <label>From <input value={start} onChange={(e) => setStart(e.target.value)} /></label>
      <label>To <input value={end} onChange={(e) => setEnd(e.target.value)} /></label>
      <p className="muted">How much should each crime type steer the route? (0–10)</p>
      {CATS.map((c) => (
        <label key={c} className="row">{c} <b>{weights[c]}</b>
          <input type="range" min="0" max="10" value={weights[c]}
                 onChange={(e) => setWeights({ ...weights, [c]: +e.target.value })} />
        </label>
      ))}
      <button type="submit">Find safest route</button>
      {status && <p className="muted">{status}</p>}
      {result && (
        <table className="stats">
          <thead><tr><th></th><th>km</th><th>safety</th></tr></thead>
          <tbody>
            <tr><td><span className="dot safe" />Safest</td><td>{result.safest.stats.length_km}</td><td>{result.safest.stats.avg_safety}</td></tr>
            <tr><td><span className="dot short" />Shortest</td><td>{result.shortest.stats.length_km}</td><td>{result.shortest.stats.avg_safety}</td></tr>
          </tbody>
          <caption>Detour {result.detour_pct}% for a safer walk</caption>
        </table>
      )}
    </form>
  );
}

export function RouteLayer({ route }) {
  const map = useMap();
  useEffect(() => {
    map.fitBounds([...route.safest.coords, ...route.shortest.coords], { padding: [40, 40] });
  }, [route, map]);
  return (
    <>
      <Polyline positions={route.shortest.coords} pathOptions={{ color: "#d9534f", weight: 4, dashArray: "6 6" }} />
      <Polyline positions={route.safest.coords} pathOptions={{ color: "#2e7d32", weight: 5 }} />
      <CircleMarker center={[route.start.lat, route.start.lon]} radius={7}><Tooltip>Start</Tooltip></CircleMarker>
      <CircleMarker center={[route.end.lat, route.end.lon]} radius={7}><Tooltip>End</Tooltip></CircleMarker>
    </>
  );
}
