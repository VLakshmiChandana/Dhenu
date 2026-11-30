import { useQuery } from "@tanstack/react-query";
import { api } from "../lib/api";
import { fmtDate, fmtPct, severityColor } from "../lib/format";
import NdviChart from "../components/NdviChart";
import FieldMap from "../components/FieldMap";
import StatCard from "../components/StatCard";
import { qualitySummary } from "../lib/format";
import type { DiseaseHistoryItem } from "../lib/types";

const ROLE_LABEL: Record<string, string> = {
  farmer: "Farmer",
  agro_officer: "Agri officer",
  admin: "Administrator",
};

const ROLE_BLURB: Record<string, string> = {
  farmer: "You are seeing your own farm: fields, satellite vegetation index, scans and alerts.",
  agro_officer: "You are seeing the platform: farmers served, escalations waiting for you and the models in production.",
  admin: "You are seeing the platform: farmers served, escalations waiting for you and the models in production.",
};

/** The signed-in identity strip: every user can see who they are and what the page means for them. */
function IdentityBar({
  fullName, email, role,
}: { fullName?: string; email?: string; role?: string }) {
  const label = ROLE_LABEL[role ?? ""] ?? role ?? "—";
  const initial = (fullName ?? email ?? "?").trim().charAt(0).toUpperCase();
  return (
    <div
      className="card"
      style={{ display: "flex", alignItems: "center", gap: 14, padding: "12px 16px", marginBottom: 16 }}
    >
      <div
        style={{
          width: 38, height: 38, borderRadius: 10, display: "grid", placeItems: "center",
          background: "var(--accent)", color: "#08111c", fontWeight: 800, fontSize: 17,
        }}
      >
        {initial}
      </div>
      <div style={{ flex: 1, minWidth: 0 }}>
        <div style={{ fontWeight: 700, fontSize: 15 }}>
          {fullName ?? email ?? "Signed in"}
          <span className="badge info" style={{ marginLeft: 8, verticalAlign: "middle" }}>{label}</span>
        </div>
        <div style={{ color: "var(--muted)", fontSize: 12.5, marginTop: 2 }}>
          {email} · {ROLE_BLURB[role ?? ""] ?? "Signed in to Dhenu."}
        </div>
      </div>
    </div>
  );
}

export default function Dashboard() {
  const me = useQuery({ queryKey: ["me"], queryFn: api.me });
  const profile = useQuery({ queryKey: ["profile"], queryFn: api.profile });
  const fields = profile.data?.fields ?? [];
  const firstField = fields[0];
  const isStaff = me.data?.role === "agro_officer" || me.data?.role === "admin";

  const ndvi = useQuery({
    queryKey: ["ndvi", firstField?.id],
    queryFn: () => api.ndvi(firstField!.id),
    enabled: !!firstField?.id,
  });

  const history = useQuery({ queryKey: ["disease-history"], queryFn: api.diseaseHistory });
  const latest = ndvi.data?.[ndvi.data.length - 1];
  const recent: DiseaseHistoryItem[] = history.data ?? [];
  const alerts = recent.filter((r) => r.severity === "critical" || r.severity === "high");

  return (
    <>
      <div className="page-head">
        <h1>Dashboard</h1>
        <p>
          {isStaff
            ? "Platform view — farmers served, escalations waiting for an officer and the models in production."
            : "Crop health across your fields — satellite, soil and model signals in one view."}
        </p>
      </div>

      <IdentityBar fullName={me.data?.full_name} email={me.data?.email} role={me.data?.role} />

      {isStaff ? (
        <StaffDashboard />
      ) : (
        <>
          <div className="grid grid-4" style={{ marginBottom: 16 }}>
            <StatCard label="Fields monitored" value={fields.length} delta={`${(profile.data?.farmer as any)?.village ?? "—"}`} />
            <StatCard label="Latest NDVI" value={latest ? latest.ndvi.toFixed(3) : "—"} delta={latest ? fmtDate(latest.observed_on) : "awaiting Sentinel-2"} tone={latest && latest.ndvi > 0.55 ? "ok" : "warn"} />
            <StatCard label="Scans analysed" value={recent.length} delta="lifetime" />
            <StatCard label="Open alerts" value={alerts.length} delta="high / critical severity" tone={alerts.length ? "bad" : "ok"} />
          </div>

          <div className="grid grid-2">
            <div className="card">
              <h3>Vegetation index — {firstField?.name ?? "no field"}</h3>
              <p className="hint">NDVI from Sentinel-2 L2A (10 m). Below 0.4 usually signals water or nutrient stress.</p>
              <NdviChart data={ndvi.data ?? []} />
            </div>

            <div className="card">
              <h3>Plot boundary</h3>
              <p className="hint">Field polygon with the most recent NDVI value as fill.</p>
              <FieldMap geojson={(firstField as any)?.geojson} ndvi={latest?.ndvi ?? null} />
            </div>

            <div className="card" style={{ gridColumn: "1 / -1" }}>
              <h3>Recent diagnoses</h3>
              <p className="hint">Every prediction carries a confidence and a severity tier. Low-confidence results are escalated rather than guessed.</p>
              {recent.length === 0 ? (
                <div className="empty">No scans yet — head to <b>Disease Scan</b> and upload a leaf photo.</div>
              ) : (
                <table>
                  <thead>
                    <tr><th>Detected</th><th>Confidence</th><th>Severity</th><th>Date</th></tr>
                  </thead>
                  <tbody>
                    {recent.slice(0, 8).map((r) => (
                      <tr key={r.id}>
                        <td style={{ textTransform: "capitalize" }}>{r.label.replace(/_/g, " ")}</td>
                        <td>{fmtPct(r.confidence)}</td>
                        <td>
                          <span className="badge" style={{ background: `${severityColor[r.severity ?? "unknown"]}22`, color: severityColor[r.severity ?? "unknown"] }}>
                            {r.severity ?? "unknown"}
                          </span>
                        </td>
                        <td style={{ color: "var(--muted)" }}>{fmtDate(r.created_at)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>
          </div>
        </>
      )}
    </>
  );
}

/** Officer / administrator view: the platform, not one farm. */
function StaffDashboard() {
  const stats = useQuery({ queryKey: ["admin-stats"], queryFn: api.adminStats });
  const models = useQuery({ queryKey: ["admin-models"], queryFn: api.adminModels });
  const esc = useQuery({ queryKey: ["escalations"], queryFn: api.escalations });

  const s = stats.data ?? {};
  const registry = (models.data?.models ?? []) as Record<string, unknown>[];

  return (
    <>
      <div className="grid grid-4" style={{ marginBottom: 16 }}>
        <StatCard label="Farmers served" value={Number(s.farmers ?? 0)} delta={`${Number(s.users ?? 0)} registered users`} />
        <StatCard label="Fields monitored" value={Number(s.fields ?? 0)} delta="across the platform" />
        <StatCard label="Leaf scans" value={Number(s.disease_predictions ?? 0)} delta={`${Number(s.yield_forecasts ?? 0)} yield forecasts`} />
        <StatCard
          label="Waiting for an officer"
          value={Number(s.open_escalations ?? 0)}
          delta="advisor escalations"
          tone={Number(s.open_escalations ?? 0) ? "warn" : "ok"}
        />
      </div>

      <div className="grid grid-2">
        <div className="card">
          <h3>Escalations — questions the knowledge base could not answer</h3>
          <p className="hint">
            The advisor escalates instead of guessing. These are the farmer questions that need a human answer.
          </p>
          {esc.isLoading && <div className="empty"><span className="spinner" /> Loading…</div>}
          {esc.data && esc.data.length === 0 && (
            <div className="empty">Nothing is waiting — every question so far was answered from the knowledge base.</div>
          )}
          {esc.data && esc.data.length > 0 && (
            <table>
              <thead><tr><th>Question</th><th>Asked</th></tr></thead>
              <tbody>
                {esc.data.slice(0, 8).map((e) => (
                  <tr key={e.id}>
                    <td>{e.question || "—"}</td>
                    <td style={{ color: "var(--muted)", whiteSpace: "nowrap" }}>{fmtDate(e.created_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>

        <div className="card">
          <h3>Models in production</h3>
          <p className="hint">What is actually serving predictions right now, and how it measured.</p>
          {registry.length === 0 && <div className="empty">No models registered yet.</div>}
          {registry.map((m, i) => (
            <div key={i} style={{ padding: "10px 0", borderBottom: "1px solid var(--line)" }}>
              <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                <b>{String(m.name)}</b>
                <span className="badge ok">{String(m.stage)}</span>
                <span style={{ color: "var(--muted)", fontSize: 12.5 }}>{String(m.version)}</span>
              </div>
              <div style={{ color: "var(--muted)", fontSize: 12.5, marginTop: 4 }}>
                {qualitySummary(m.metrics as Record<string, unknown>)}
              </div>
            </div>
          ))}
          <div style={{ marginTop: 12, fontSize: 12.5, color: "var(--muted)" }}>
            Full registry, measured evaluation results and one-click rollback: <b>Model Registry</b> in the sidebar.
          </div>
        </div>
      </div>
    </>
  );
}
