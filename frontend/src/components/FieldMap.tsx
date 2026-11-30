import { ndviColor } from "../lib/format";

/** Self-contained SVG plot renderer - renders the real GeoJSON polygon
 *  without depending on external tile servers (works fully offline). */
export default function FieldMap({ geojson, ndvi }: { geojson?: string | null; ndvi?: number | null }) {
  if (!geojson) {
    return <div className="empty">No plot boundary recorded. Add a GeoJSON polygon to visualise the field.</div>;
  }
  let pts: [number, number][] = [];
  try {
    const g = JSON.parse(geojson);
    pts = g.coordinates[0] as [number, number][];
  } catch {
    return <div className="empty">Could not parse the plot boundary.</div>;
  }
  if (pts.length < 3) return <div className="empty">Plot boundary needs at least 3 points.</div>;

  const xs = pts.map((p) => p[0]);
  const ys = pts.map((p) => p[1]);
  const minX = Math.min(...xs), maxX = Math.max(...xs);
  const minY = Math.min(...ys), maxY = Math.max(...ys);
  const sx = (v: number) => ((v - minX) / (maxX - minX || 1)) * 76 + 12;
  const sy = (v: number) => 88 - ((v - minY) / (maxY - minY || 1)) * 76;

  const path = pts.map((p, i) => `${i === 0 ? "M" : "L"}${sx(p[0]).toFixed(2)},${sy(p[1]).toFixed(2)}`).join(" ") + " Z";
  const fill = ndvi == null ? "#1a2540" : ndviColor(ndvi);

  return (
    <div>
      <div className="map-wrap">
        <svg viewBox="0 0 100 100" style={{ width: "100%", height: 220, display: "block" }}>
          <defs>
            <pattern id="grid" width="6" height="6" patternUnits="userSpaceOnUse">
              <path d="M6 0 L0 0 0 6" fill="none" stroke="#1b2740" strokeWidth="0.4" />
            </pattern>
          </defs>
          <rect width="100" height="100" fill="url(#grid)" rx="4" />
          <path d={path} fill={fill} fillOpacity="0.55" stroke={fill} strokeWidth="1.1" strokeLinejoin="round" />
          {pts.slice(0, -1).map((p, i) => (
            <circle key={i} cx={sx(p[0])} cy={sy(p[1])} r="1.1" fill="#e8eef9" opacity="0.8" />
          ))}
          <text x="13" y="10" fill="#93a4c4" fontSize="4.2">
            {(maxX - minX).toFixed(4)}° lon × {(maxY - minY).toFixed(4)}° lat
          </text>
        </svg>
      </div>
      <div className="legend">
        {[[0.0, "#d73027"], [0.2, "#fee08b"], [0.4, "#91cf60"], [0.6, "#1a9850"], [0.75, "#004529"]].map(([v, c]) => (
          <span key={String(v)}><i style={{ background: c }} />NDVI {v}</span>
        ))}
      </div>
    </div>
  );
}
