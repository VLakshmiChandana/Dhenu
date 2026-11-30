export default function StatCard({ label, value, delta, tone }: { label: string; value: string | number; delta?: string; tone?: "ok" | "warn" | "bad" | "info" }) {
  return (
    <div className="card stat">
      <div className="label">{label}</div>
      <div className="value" style={tone === "bad" ? { color: "var(--danger)" } : tone === "ok" ? { color: "var(--accent)" } : undefined}>
        {value}
      </div>
      {delta && <div className="delta">{delta}</div>}
    </div>
  );
}
