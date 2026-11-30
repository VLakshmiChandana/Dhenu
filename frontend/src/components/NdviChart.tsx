import {
  CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { fmtDate } from "../lib/format";
import type { NdviPoint } from "../lib/types";

export default function NdviChart({ data }: { data: NdviPoint[] }) {
  if (!data.length) return <div className="empty">No NDVI observations yet — the nightly Sentinel-2 job will populate this.</div>;
  const rows = data.map((d) => ({ date: d.observed_on, ndvi: Number(d.ndvi.toFixed(3)), evi: d.evi ?? null }));
  return (
    <ResponsiveContainer width="100%" height={230}>
      <LineChart data={rows} margin={{ top: 6, right: 12, bottom: 4, left: -18 }}>
        <CartesianGrid stroke="#24314f" strokeDasharray="3 3" />
        <XAxis dataKey="date" tickFormatter={fmtDate} stroke="#93a4c4" fontSize={11} />
        <YAxis domain={[0, 1]} stroke="#93a4c4" fontSize={11} />
        <Tooltip
          contentStyle={{ background: "#131c2e", border: "1px solid #24314f", borderRadius: 10, fontSize: 12 }}
          labelFormatter={(l) => fmtDate(String(l))}
        />
        <ReferenceLine y={0.4} stroke="#f59e0b" strokeDasharray="4 4" label={{ value: "stress threshold", fill: "#f59e0b", fontSize: 10, position: "insideTopRight" }} />
        <Line type="monotone" dataKey="ndvi" stroke="#35c27a" strokeWidth={2.4} dot={{ r: 2.5 }} />
      </LineChart>
    </ResponsiveContainer>
  );
}
