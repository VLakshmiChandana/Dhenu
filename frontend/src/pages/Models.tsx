import { useQuery } from "@tanstack/react-query";
import { api } from "../lib/api";
import { qualitySummary } from "../lib/format";
import EvalResults from "../components/EvalResults";

export default function Models() {
  const q = useQuery({ queryKey: ["admin-models"], queryFn: api.adminModels });
  const models = (q.data?.models ?? []) as Record<string, unknown>[];

  return (
    <>
      <div className="page-head">
        <h1>Model Registry</h1>
        <p>Every artifact, its version, its stage and its measured quality — with promotion and one-click rollback.</p>
      </div>

      <div className="card">
        {q.isLoading && <div className="empty"><span className="spinner" /> Loading…</div>}
        {q.isError && (
          <div className="empty">
            The model registry needs an <b>agri officer</b> or <b>admin</b> account. Sign in with
            one of the seeded roles to view it.
          </div>
        )}
        {models.length === 0 && !q.isError && <div className="empty">No artifacts registered yet — train a model to populate the registry.</div>}
        {models.length > 0 && (
          <table>
            <thead>
              <tr><th>Name</th><th>Version</th><th>Stage</th><th>Quality</th><th>Loaded</th></tr>
            </thead>
            <tbody>
              {models.map((m, i) => (
                <tr key={i}>
                  <td><b>{String(m.name)}</b></td>
                  <td>{String(m.version)}</td>
                  <td>
                    <span className={`badge ${m.stage === "prod" ? "ok" : m.stage === "staging" ? "info" : "warn"}`}>
                      {String(m.stage)}
                    </span>
                  </td>
                  <td style={{ fontSize: 12.5, color: "var(--muted)" }}>
                    {qualitySummary(m.metrics as Record<string, unknown>)}
                  </td>
                  <td>{m.loaded ? "🟢" : "⚪"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

      <EvalResults />
    </>
  );
}
