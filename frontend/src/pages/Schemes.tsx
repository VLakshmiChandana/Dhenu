import { useQuery } from "@tanstack/react-query";
import { api } from "../lib/api";
import { fmtPct } from "../lib/format";

export default function Schemes() {
  const q = useQuery({ queryKey: ["schemes"], queryFn: api.schemes });
  const rows = q.data ?? [];

  return (
    <>
      <div className="page-head">
        <h1>Scheme Eligibility</h1>
        <p>Rule-based eligibility with a learned uptake-propensity score, and the exact reason for every decision.</p>
      </div>

      <div className="card">
        {q.isLoading && <div className="empty"><span className="spinner" /> Matching schemes…</div>}
        {q.isError && <div className="empty">Could not load schemes — is the API running?</div>}
        {!q.isLoading && !q.isError && rows.length === 0 && (
          <div className="empty">No schemes matched. Add a farmer profile with state and land area.</div>
        )}
        {rows.length > 0 && (
          <table>
            <thead>
              <tr><th>Scheme</th><th>Eligible</th><th>Score</th><th>Why</th><th>Missing</th><th></th></tr>
            </thead>
            <tbody>
              {rows.map((s) => (
                <tr key={s.code}>
                  <td>
                    <b>{s.name}</b>
                    <div style={{ color: "var(--muted)", fontSize: 12 }}>{s.code}</div>
                  </td>
                  <td>
                    <span className={`badge ${s.eligible ? "ok" : "bad"}`}>{s.eligible ? "eligible" : "not eligible"}</span>
                  </td>
                  <td>{fmtPct(s.score)}</td>
                  <td style={{ maxWidth: 300, fontSize: 12.5, color: "var(--muted)" }}>
                    {s.reasons.slice(0, 3).join(" · ")}
                  </td>
                  <td style={{ fontSize: 12.5, color: "var(--warn)" }}>
                    {s.missing_requirements.length ? s.missing_requirements.join(", ") : "—"}
                  </td>
                  <td>
                    {s.apply_url && (
                      <a href={s.apply_url} target="_blank" rel="noreferrer" className="btn" style={{ textDecoration: "none", fontSize: 12.5, padding: "6px 11px" }}>
                        Apply
                      </a>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </>
  );
}
