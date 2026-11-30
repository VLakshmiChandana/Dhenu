import { useQuery } from "@tanstack/react-query";
import { api } from "../lib/api";

interface Headline {
  [k: string]: unknown;
}

interface EvalResult {
  file: string;
  version?: string;
  headline: Headline;
}

function Row({ label, value }: { label: string; value: unknown }) {
  if (value === undefined || value === null || value === "") return null;
  return (
    <div className="eval-row">
      <span className="eval-label">{label}</span>
      <span className="eval-value">{String(value)}</span>
    </div>
  );
}

const LABELS: Record<string, string> = {
  macro_f1: "Golden macro-F1",
  accuracy: "Golden accuracy",
  ece: "ECE (calibrated)",
  ece_before_calibration: "ECE before calibration",
  temperature: "Fitted temperature",
  "coverage_at_0.55": "Coverage @ 0.55 threshold",
  "accuracy_at_0.55": "Accuracy @ 0.55 threshold",
  encoder: "Dense encoder",
  lexical_weight: "Lexical weight",
  dense_weight: "Dense weight",
  "golden_hit@1": "Retrieval hit@1",
  "golden_hit@5": "Retrieval hit@5",
  "golden_mrr@5": "Retrieval MRR@5",
  "golden_ndcg@5": "Retrieval nDCG@5",
  "paraphrase_mrr@5": "Paraphrase MRR@5",
  ablation_lexical_mrr: "Ablation · BM25-only MRR@5",
  ablation_dense_mrr: "Ablation · dense-only MRR@5",
  split: "Validation split",
  mae: "MAE (t/ha)",
  rmse: "RMSE (t/ha)",
  r2: "R²",
  interval_coverage: "Conformal coverage",
  nominal_coverage: "Nominal coverage",
};

const ORDER = [
  "macro_f1", "accuracy", "ece", "ece_before_calibration", "temperature",
  "coverage_at_0.55", "accuracy_at_0.55",
  "encoder", "lexical_weight", "dense_weight",
  "golden_hit@1", "golden_hit@5", "golden_mrr@5", "golden_ndcg@5", "paraphrase_mrr@5",
  "ablation_lexical_mrr", "ablation_dense_mrr",
  "split", "mae", "rmse", "r2", "interval_coverage", "nominal_coverage",
];

const TITLES: Record<string, string> = {
  "disease_v1.0.0.json": "Leaf disease classifier",
  "encoder_comparison.json": "Retrieval — hybrid vs. ablations",
  "yield_v1.0.0.json": "Yield forecaster",
  "retrieval_metrics.json": "Retrieval (legacy harness)",
};

/**
 * Shows the measured evaluation artefacts on disk.
 *
 * Every number here is read from `results/*.json`, which is written by the
 * training and evaluation scripts - nothing is hard-coded in the UI.
 */
export default function EvalResults() {
  const q = useQuery({ queryKey: ["evaluations"], queryFn: api.evaluations });

  const results = (q.data?.results ?? []) as EvalResult[];

  return (
    <div className="card" style={{ marginTop: 16 }}>
      <h3>Measured evaluation results</h3>
      <p className="hint">
        Read live from <code>results/*.json</code> — written by the training and evaluation
        scripts, never typed into the interface.
      </p>

      {q.isLoading && <div className="empty"><span className="spinner" /> Loading…</div>}
      {q.isError && (
        <div className="empty">
          Evaluation results require the <b>officer</b> or <b>admin</b> role.
        </div>
      )}
      {!q.isLoading && !q.isError && results.length === 0 && (
        <div className="empty">No evaluation artefacts yet — run the training and eval scripts.</div>
      )}

      <div className="grid grid-2" style={{ marginTop: 12 }}>
        {results.map((r) => {
          const keys = ORDER.filter((k) => r.headline[k] !== undefined && r.headline[k] !== null);
          if (keys.length === 0) return null;
          return (
            <div key={r.file} className="eval-card">
              <div className="eval-title">
                {TITLES[r.file] ?? r.file.replace(/\.json$/, "").replace(/_/g, " ")}
                {r.version && <span className="badge info">{r.version}</span>}
              </div>
              {keys.map((k) => (
                <Row key={k} label={LABELS[k] ?? k} value={r.headline[k]} />
              ))}
            </div>
          );
        })}
      </div>
    </div>
  );
}
