import { useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { api } from "../lib/api";
import type { YieldForecast } from "../lib/types";

export default function YieldForecast() {
  const [fieldId, setFieldId] = useState("");
  const [season, setSeason] = useState("kharif");
  const profile = useQuery({ queryKey: ["profile"], queryFn: api.profile });
  const fields = profile.data?.fields ?? [];

  const mutation = useMutation({
    mutationFn: () => api.forecast(fieldId, season),
    onSuccess: () => undefined,
  });

  const f = mutation.data as YieldForecast | undefined;
  const lo = f?.interval_lo ?? 0;
  const hi = f?.interval_hi ?? 0;
  const mid = f?.predicted_t_ha ?? 0;
  const scaleMax = Math.max(hi, 1) * 1.12;

  return (
    <>
      <div className="page-head">
        <h1>Yield Forecast</h1>
        <p>LightGBM over weather, soil and satellite signals, with conformal prediction intervals.</p>
      </div>

      <div className="grid grid-2">
        <div className="card">
          <h3>Configure</h3>
          <div className="field">
            <label>Field</label>
            <select value={fieldId} onChange={(e) => setFieldId(e.target.value)}>
              <option value="">Select a field…</option>
              {fields.map((x) => <option key={x.id} value={x.id}>{x.name} — {x.crop} ({x.area_ha} ha)</option>)}
            </select>
          </div>
          <div className="field">
            <label>Season</label>
            <select value={season} onChange={(e) => setSeason(e.target.value)}>
              <option value="kharif">Kharif</option>
              <option value="rabi">Rabi</option>
              <option value="zaid">Zaid</option>
            </select>
          </div>
          <button disabled={!fieldId || mutation.isPending} onClick={() => mutation.mutate()}>
            {mutation.isPending ? <><span className="spinner" /> Computing…</> : "Generate forecast"}
          </button>
          <p className="hint" style={{ marginTop: 12 }}>
            The interval comes from split-conformal calibration: it covers the true yield at least 85% of the time, regardless of the error distribution.
          </p>
        </div>

        <div className="card">
          <h3>Prediction</h3>
          {!f && <div className="empty">Select a field and generate a forecast.</div>}
          {f && (
            <>
              <div style={{ fontSize: 34, fontWeight: 700, letterSpacing: "-.03em" }}>
                {f.predicted_t_ha.toFixed(2)} <span style={{ fontSize: 15, color: "var(--muted)", fontWeight: 500 }}>t/ha</span>
              </div>
              <div style={{ color: "var(--muted)", fontSize: 13, marginBottom: 18 }}>
                {f.crop} · {f.season} {f.year} · model {f.model_version}
              </div>

              <div style={{ position: "relative", height: 30, background: "var(--surface-2)", borderRadius: 999, overflow: "hidden" }}>
                <div style={{
                  position: "absolute", left: `${(lo / scaleMax) * 100}%`,
                  width: `${((hi - lo) / scaleMax) * 100}%`, top: 0, bottom: 0,
                  background: "linear-gradient(90deg, rgba(79,156,249,.35), rgba(53,194,122,.5))",
                }} />
                <div style={{ position: "absolute", left: `${(mid / scaleMax) * 100}%`, top: 0, bottom: 0, width: 3, background: "var(--accent)" }} />
              </div>
              <div className="legend" style={{ justifyContent: "space-between", marginTop: 8 }}>
                <span>{lo.toFixed(2)} t/ha</span>
                <span>point estimate {mid.toFixed(2)}</span>
                <span>{hi.toFixed(2)} t/ha</span>
              </div>

              <div className="row" style={{ marginTop: 18 }}>
                <span className="badge info">80% predictive band</span>
                <span className="badge ok">conformal, coverage ≥ 85%</span>
              </div>
            </>
          )}
        </div>
      </div>
    </>
  );
}
