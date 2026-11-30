export const fmtPct = (v: number | null | undefined, digits = 1) =>
  v == null ? "—" : `${(v * 100).toFixed(digits)}%`;

export const fmtNum = (v: number | null | undefined, digits = 2) =>
  v == null ? "—" : v.toFixed(digits);

export const fmtDate = (iso: string) => {
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? "—" : d.toLocaleDateString("en-IN", { day: "2-digit", month: "short", year: "numeric" });
};

export const severityColor: Record<string, string> = {
  none: "#22c55e",
  low: "#84cc16",
  moderate: "#f59e0b",
  high: "#f97316",
  critical: "#ef4444",
  unknown: "#94a3b8",
};

export const ndviColor = (ndvi: number) => {
  if (ndvi < 0.2) return "#d73027";
  if (ndvi < 0.4) return "#fee08b";
  if (ndvi < 0.6) return "#91cf60";
  if (ndvi < 0.75) return "#1a9850";
  return "#004529";
};

const asNum = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);

/**
 * Turn the metrics blob of a registered model into one readable line.
 *
 * The registry stores the full metric dictionary that the training script
 * wrote, and dumping it as raw JSON in a table cell told the reader nothing.
 * This picks the headline numbers of each model family and leaves the full
 * dictionary to the evaluation panel.
 */
export function qualitySummary(metrics: Record<string, unknown> | undefined | null): string {
  if (!metrics || typeof metrics !== "object") return "no metrics recorded";

  const golden = (metrics.golden ?? metrics) as Record<string, unknown>;
  const parts: string[] = [];

  const acc = asNum(golden.accuracy);
  const f1 = asNum(golden.macro_f1);
  const ece = asNum(golden.ece);
  const temp = asNum(golden.temperature);
  const mae = asNum(metrics.mae);
  const r2 = asNum(metrics.r2);
  const cov = asNum(metrics.interval_coverage ?? golden.interval_coverage);

  if (acc != null) parts.push(`accuracy ${acc.toFixed(4)}`);
  if (f1 != null) parts.push(`macro-F1 ${f1.toFixed(4)}`);
  if (ece != null) parts.push(`ECE ${ece.toFixed(4)}`);
  if (temp != null) parts.push(`temperature ${temp.toFixed(4)}`);
  if (mae != null) parts.push(`MAE ${mae.toFixed(3)} t/ha`);
  if (r2 != null) parts.push(`R² ${r2.toFixed(4)}`);
  if (cov != null) parts.push(`interval coverage ${(cov * 100).toFixed(1)}%`);

  const n = asNum(golden.n);
  if (n != null) parts.push(`n=${n}`);

  if (!parts.length) {
    const keys = Object.keys(metrics).slice(0, 4);
    return keys.length ? keys.join(" · ") : "no metrics recorded";
  }
  return parts.join(" · ");
}
