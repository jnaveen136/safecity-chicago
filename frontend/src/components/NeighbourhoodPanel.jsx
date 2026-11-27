import { useState } from "react";
import { api } from "../api.js";

const CRITERIA = [["safety_w", "Safety at night", 10], ["affordability_w", "Affordability", 5],
                  ["nightlife_w", "Nightlife", 3], ["family_w", "Family-friendly", 3],
                  ["walkability_w", "Walkability", 3]];

export default function NeighbourhoodPanel() {
  const [rent, setRent] = useState({ min_rent: 800, max_rent: 2000 });
  const [w, setW] = useState(Object.fromEntries(CRITERIA.map(([k, , v]) => [k, v])));
  const [rows, setRows] = useState([]);
  const [status, setStatus] = useState("");

  async function go(e) {
    e.preventDefault();
    try { setRows((await api("/neighbourhood", { ...rent, ...w })).results); setStatus(""); }
    catch (err) { setRows([]); setStatus(err.message); }
  }

  return (
    <form onSubmit={go}>
      <label className="row">Rent from $<input type="number" value={rent.min_rent}
        onChange={(e) => setRent({ ...rent, min_rent: +e.target.value })} /></label>
      <label className="row">to $<input type="number" value={rent.max_rent}
        onChange={(e) => setRent({ ...rent, max_rent: +e.target.value })} /></label>
      {CRITERIA.map(([k, label]) => (
        <label key={k} className="row">{label} <b>{w[k]}</b>
          <input type="range" min="0" max="10" value={w[k]} onChange={(e) => setW({ ...w, [k]: +e.target.value })} />
        </label>
      ))}
      <button type="submit">Recommend</button>
      {status && <p className="muted">{status}</p>}
      <ol className="results">
        {rows.map((r) => (
          <li key={r.name}><b>{r.name}</b> — score {r.score}/10<br />
            <span className="muted">~${r.estimated_rent}/mo · night safety {r.avg_night_safety} · walk {r.walkability}</span>
          </li>
        ))}
      </ol>
    </form>
  );
}
