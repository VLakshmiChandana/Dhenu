import { useRef, useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { api } from "../lib/api";
import { fmtPct, severityColor } from "../lib/format";
import type { DiseasePrediction } from "../lib/types";

export default function DiseaseScan() {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [drag, setDrag] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  const mutation = useMutation({ mutationFn: () => api.predictDisease(file!) });

  const pick = (f: File | undefined) => {
    if (!f) return;
    setFile(f);
    setPreview(URL.createObjectURL(f));
    mutation.reset();
  };

  const result = mutation.data as DiseasePrediction | undefined;

  return (
    <>
      <div className="page-head">
        <h1>Disease Scan</h1>
        <p>On-device style leaf diagnosis with calibrated confidence, Grad-CAM saliency and automatic escalation.</p>
      </div>

      <div className="grid grid-2">
        <div className="card">
          <h3>Upload a leaf photo</h3>
          <p className="hint">JPEG/PNG up to 12 MB. Field photos work better than lab shots.</p>
          <div
            className={`dropzone${drag ? " drag" : ""}`}
            onClick={() => inputRef.current?.click()}
            onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
            onDragLeave={() => setDrag(false)}
            onDrop={(e) => { e.preventDefault(); setDrag(false); pick(e.dataTransfer.files?.[0]); }}
          >
            {preview ? (
              <img src={preview} alt="leaf preview" style={{ maxHeight: 260, borderRadius: 10, margin: "0 auto" }} />
            ) : (
              <>
                <div style={{ fontSize: 34, marginBottom: 8 }}>🍃</div>
                <div>Drag a photo here, or click to browse</div>
              </>
            )}
          </div>
          <input ref={inputRef} type="file" accept="image/*" hidden onChange={(e) => pick(e.target.files?.[0])} />

          <div className="row" style={{ marginTop: 14 }}>
            <button disabled={!file || mutation.isPending} onClick={() => mutation.mutate()}>
              {mutation.isPending ? <><span className="spinner" /> Analysing…</> : "Analyse leaf"}
            </button>
            {file && <button className="ghost" onClick={() => { setFile(null); setPreview(null); }}>Clear</button>}
          </div>
        </div>

        <div className="card">
          <h3>Result</h3>
          {!result && <div className="empty">No result yet.</div>}
          {result && (
            <>
              <div className="spread" style={{ marginBottom: 10 }}>
                <div>
                  <div style={{ fontSize: 21, fontWeight: 700, textTransform: "capitalize" }}>
                    {result.label.replace(/_/g, " ")}
                  </div>
                  <div style={{ color: "var(--muted)", fontSize: 12.5 }}>
                    model {result.model_version} · {result.latency_ms?.toFixed(0)} ms
                  </div>
                </div>
                <span className="badge" style={{ background: `${severityColor[result.severity ?? "unknown"]}22`, color: severityColor[result.severity ?? "unknown"] }}>
                  {result.severity ?? "unknown"}
                </span>
              </div>

              <div style={{ margin: "10px 0 4px" }}>
                <div className="spread" style={{ fontSize: 12.5, color: "var(--muted)" }}>
                  <span>Calibrated confidence</span><span>{fmtPct(result.confidence)}</span>
                </div>
                <div style={{ height: 8, background: "var(--surface-2)", borderRadius: 999, overflow: "hidden", marginTop: 6 }}>
                  <div style={{ width: `${result.confidence * 100}%`, height: "100%", background: severityColor[result.severity ?? "unknown"] }} />
                </div>
              </div>

              {result.is_abstained && (
                <div className="msg system" style={{ marginTop: 14 }}>
                  Confidence below the abstention threshold — the model refuses to guess and this case is routed to an agri officer.
                </div>
              )}

              {result.advice && (
                <div style={{ marginTop: 14, padding: 13, background: "var(--surface-2)", borderRadius: 11, fontSize: 13.5, lineHeight: 1.65 }}>
                  <b style={{ color: "var(--accent)" }}>Recommendation</b>
                  <div style={{ marginTop: 6 }}>{result.advice}</div>
                </div>
              )}

              <table style={{ marginTop: 14 }}>
                <thead><tr><th>Class</th><th>Probability</th></tr></thead>
                <tbody>
                  {(result.topk ?? []).map((t) => (
                    <tr key={t.label}>
                      <td style={{ textTransform: "capitalize" }}>{t.label.replace(/_/g, " ")}</td>
                      <td>{fmtPct(t.prob)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>

              {result.gradcam_url && (
                <div style={{ marginTop: 14 }}>
                  <div style={{ fontSize: 12.5, color: "var(--muted)", marginBottom: 6 }}>Grad-CAM saliency (what the model looked at)</div>
                  <img src={result.gradcam_url} alt="gradcam" style={{ width: "100%", borderRadius: 10 }} />
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </>
  );
}
