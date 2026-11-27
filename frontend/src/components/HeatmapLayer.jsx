import { useEffect, useState } from "react";
import { CircleMarker, Tooltip } from "react-leaflet";
import { api } from "../api.js";

// 0 (dangerous) -> red, 10 (safe) -> green
export const scoreColor = (s) => `hsl(${Math.max(0, Math.min(10, s)) * 12}, 80%, 45%)`;

export default function HeatmapLayer({ hour, category }) {
  const [points, setPoints] = useState([]);

  useEffect(() => {
    let live = true;
    api("/heatmap", { hour, category }).then((r) => live && setPoints(r.data)).catch(() => setPoints([]));
    return () => { live = false; };
  }, [hour, category]);

  return points.map((p, i) => {
    const score = p.score ?? 10 * (1 - p.danger);
    if (score > 9.5) return null;           // skip near-zero-risk cells to keep the map readable
    return (
      <CircleMarker key={i} center={[p.lat, p.lon]} radius={5} stroke={false}
                    pathOptions={{ fillColor: scoreColor(score), fillOpacity: 0.7 }}>
        <Tooltip>safety {score.toFixed(1)}{p.cat ? ` · mostly ${p.cat}` : ""}</Tooltip>
      </CircleMarker>
    );
  });
}
