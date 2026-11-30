import type {
  ChatAnswer,
  DiseaseHistoryItem,
  DiseasePrediction,
  Field,
  NdviPoint,
  SchemeMatch,
  YieldForecast,
} from "./types";

/**
 * Offline demo dataset.
 *
 * Used when VITE_DEMO=true so the whole UI can be explored (and screenshotted,
 * and linked in a portfolio) without a running API or database. The shapes
 * mirror the real API responses exactly.
 */

const FIELDS: Field[] = [
  {
    id: "f1",
    name: "North plot",
    area_ha: 1.0,
    crop: "groundnut",
    variety: "KCG-2",
    planting_date: "2026-06-12",
    geojson: JSON.stringify({
      type: "Polygon",
      coordinates: [[
        [76.6900, 12.5200], [76.6950, 12.5200], [76.6955, 12.5245],
        [76.6902, 12.5250], [76.6898, 12.5225], [76.6900, 12.5200],
      ]],
    }),
  },
  {
    id: "f2",
    name: "Canal field",
    area_ha: 0.8,
    crop: "ragi",
    variety: "Indira-1",
    planting_date: "2026-07-28",
    geojson: JSON.stringify({
      type: "Polygon",
      coordinates: [[
        [76.6960, 12.5205], [76.7005, 12.5205], [76.7008, 12.5248],
        [76.6962, 12.5251], [76.6960, 12.5205],
      ]],
    }),
  },
  {
    id: "f3",
    name: "Hillside terrace",
    area_ha: 0.45,
    crop: "groundnut",
    variety: "KCG-2",
    planting_date: "2026-06-20",
  },
];

function ndviSeries(): NdviPoint[] {
  const out: NdviPoint[] = [];
  const start = new Date("2026-08-05T00:00:00Z");
  const shape = [0.21, 0.29, 0.38, 0.47, 0.56, 0.63, 0.69, 0.72, 0.74, 0.71, 0.66, 0.58];
  shape.forEach((ndvi, i) => {
    const d = new Date(start);
    d.setUTCDate(d.getUTCDate() + i * 10);
    out.push({
      observed_on: d.toISOString().slice(0, 10),
      ndvi: Number((ndvi + (i % 3 === 0 ? 0.018 : -0.012)).toFixed(3)),
      evi: Number((ndvi * 0.86).toFixed(3)),
      cloud_pct: i === 4 ? 18.2 : 3.1,
      source: "sentinel-2",
    });
  });
  return out;
}

const HISTORY: DiseaseHistoryItem[] = [
  { id: "d1", label: "groundnut___early_leaf_spot", confidence: 0.912, severity: "moderate", created_at: "2026-09-14T06:22:00Z", advice: "Spray Mancozeb 75% WP @ 2.5 g/L." },
  { id: "d2", label: "groundnut___rust", confidence: 0.884, severity: "moderate", created_at: "2026-09-02T05:10:00Z" },
  { id: "d3", label: "healthy", confidence: 0.961, severity: "none", created_at: "2026-08-25T06:41:00Z" },
  { id: "d4", label: "ragi___blast", confidence: 0.703, severity: "high", created_at: "2026-08-11T07:02:00Z" },
];

const SCHEMES: SchemeMatch[] = [
  {
    code: "PM-KISAN",
    name: "PM Kisan Samman Nidhi",
    eligible: true,
    score: 0.63,
    reasons: ["land_area_ha=1.8 <= 2.0 -> pass", "land_area_ha=1.8 > 0.0 -> pass"],
    missing_requirements: [],
    apply_url: "https://pmkisan.gov.in",
    benefit: "Rs 2,000 x 3 instalments per year",
  },
  {
    code: "PMFBY",
    name: "Pradhan Mantri Fasal Bima Yojana",
    eligible: true,
    score: 0.55,
    reasons: ["land_area_ha=1.8 > 0.0 -> pass"],
    missing_requirements: ["has_bank_account"],
    apply_url: "https://pmfby.gov.in",
    benefit: "Farmer pays 2% of the sum insured for kharif",
  },
  {
    code: "KCC",
    name: "Kisan Credit Card",
    eligible: false,
    score: 0.09,
    reasons: ["has_bank_account=None not provided (assumed ok, needs verification)"],
    missing_requirements: ["has_bank_account"],
    apply_url: "https://www.myscheme.gov.in/schemes/kcc",
    benefit: "Interest subvention, collateral-free limit up to Rs 2 lakh",
  },
  {
    code: "KARNATAKA-MULITIE",
    name: "Karnataka Multi-Tasking Agricultural Worker Scheme",
    eligible: true,
    score: 0.47,
    reasons: ["state=Karnataka in ['Karnataka'] -> pass"],
    missing_requirements: [],
  },
];

const ADVISOR_ANSWER = `Based on the retrieved extension documents, early leaf spot in groundnut is managed with a protective fungicide spray of Mancozeb 75% WP at 2.5 g/L (or Chlorothalonil 75% WP at 2 g/L), applied at the first appearance of symptoms and repeated after 10–12 days if the disease persists [1]. Because your field's NDVI has fallen from 0.74 to 0.58 over the last three observations, there may be additional plant stress, so check for potassium deficiency as well [2].

Do not spray if rain is expected within 6 hours — the Kannada agro-met advisory for Mandya district forecasts rain on two of the next three days [3]. You are also eligible for crop insurance under PMFBY for this kharif season; enrolment closes at the end of the month [4].`;

const CITATIONS = [
  { chunk_id: "kvb-042#1", doc_id: "kvb-042", title: "Groundnut — disease management (KVK Mandya)", source: "agritech.tnau.ac.in", snippet: "Early leaf spot: Mancozeb 75% WP @ 2.5 g/L or Chlorothalonil 75% WP @ 2 g/L; repeat after 10–12 days...", score: 0.0312 },
  { chunk_id: "kvk-ndvi#3", doc_id: "kvk-ndvi", title: "Interpreting NDVI stress in groundnut", source: "kvk-mandya.in", snippet: "A sustained NDVI decline above 0.1 over 30 days, alongside chlorosis, indicates nutrient or water stress...", score: 0.0288 },
  { chunk_id: "imd-2026-114", doc_id: "imd-2026-114", title: "Agro-met advisory — Mandya, 14–17 Sep 2026", source: "imd.gov.in", snippet: "Light to moderate rain is likely over the district on 16 and 17 September. Spraying should be avoided within 6 hours of rain...", score: 0.0247 },
  { chunk_id: "pmfby-doc#0", doc_id: "pmfby-doc", title: "PMFBY — seasonal crop insurance for kharif", source: "pmfby.gov.in", snippet: "Enrolment for kharif 2026 closes on 30 September. Farmer premium is 2% of the sum insured for kharif crops...", score: 0.0198 },
];

export const mock = {
  profile: () => ({
    farmer: {
      id: "farmer-1",
      full_name: "Ravi Kumar",
      village: "Mandya",
      district: "Mandya",
      state: "Karnataka",
      land_area_ha: 1.8,
      language: "kn",
    },
    fields: FIELDS,
  }),
  fields: () => FIELDS,
  ndvi: () => ndviSeries(),
  diseaseHistory: () => HISTORY,
  predictDisease: (): DiseasePrediction => ({
    id: "p1",
    label: "groundnut___early_leaf_spot",
    confidence: 0.912,
    topk: [
      { label: "groundnut___early_leaf_spot", prob: 0.912 },
      { label: "groundnut___rust", prob: 0.051 },
      { label: "groundnut___healthy", prob: 0.019 },
      { label: "tomato___late_blight", prob: 0.007 },
      { label: "pepper___leaf_spot", prob: 0.005 },
    ],
    severity: "moderate",
    is_abstained: false,
    latency_ms: 41.2,
    model_version: "crop_disease_mobilenetv3@v1.2.0",
    advice: "Spray Mancozeb 75% WP @ 2.5 g/L or Chlorothalonil 75% WP @ 2 g/L. Repeat after 10–12 days if symptoms persist. Avoid overhead irrigation.",
  }),
  forecast: (fieldId: string): YieldForecast => ({
    id: "y1",
    field_id: fieldId,
    crop: "groundnut",
    season: "kharif",
    year: 2026,
    predicted_t_ha: 1.42,
    interval_lo: 1.08,
    interval_hi: 1.76,
    model_version: "yield_lgbm@v1.1.0",
  }),
  schemes: () => SCHEMES,
  ask: (): ChatAnswer => ({
    answer: ADVISOR_ANSWER,
    citations: CITATIONS,
    grounded: true,
    needs_officer: false,
    retrieved: 6,
    latency_ms: 842.6,
  }),
  adminModels: () => ({
    models: [
      { name: "crop_disease_mobilenetv3", version: "v1.2.0", stage: "prod", path: "artifacts/crop_disease_mobilenetv3/v1.2.0.pt", metrics: { macro_f1: 0.873, ece: 0.041 }, loaded: true },
      { name: "crop_disease_mobilenetv3", version: "v1.3.0", stage: "staging", path: "artifacts/crop_disease_mobilenetv3/v1.3.0.pt", metrics: { macro_f1: 0.881, ece: 0.038 }, loaded: false },
      { name: "yield_lgbm", version: "v1.1.0", stage: "prod", path: "artifacts/yield_lgbm/v1.1.0.json", metrics: { mae_t_ha: 0.58, r2: 0.66, interval_coverage: 0.88 }, loaded: true },
      { name: "yield_lgbm", version: "v0.9.0", stage: "archived", path: "artifacts/yield_lgbm/v0.9.0.json", metrics: { mae_t_ha: 0.71, r2: 0.58 }, loaded: false },
    ],
  }),
  adminStats: () => ({ users: 1284, farmers: 1129, schemes: 41, disease_predictions: 8742, yield_forecasts: 2103 }),
  // These mirror the real artefacts written by the training / eval scripts
  // (see results/*.json) so the offline demo shows the same measured numbers.
  evaluations: () => ({
    results: [
      {
        file: "disease_v1.0.0.json",
        version: "v1.0.0",
        headline: {
          macro_f1: 0.9809,
          accuracy: 0.9811,
          ece: 0.0611,
          ece_before_calibration: 0.2046,
          temperature: 1.8734,
          "coverage_at_0.55": 0.9947,
          "accuracy_at_0.55": 0.9824,
        },
      },
      {
        file: "encoder_comparison.json",
        headline: {
          encoder: "lsa",
          lexical_weight: 1.0,
          dense_weight: 0.0,
          "golden_hit@1": 0.85,
          "golden_hit@5": 0.95,
          "golden_mrr@5": 0.8821,
          "golden_ndcg@5": 0.7122,
          "paraphrase_mrr@5": 0.6667,
          ablation_lexical_mrr: 0.8821,
          ablation_dense_mrr: 0.7946,
        },
      },
      {
        file: "yield_v1.0.0.json",
        version: "v1.0.0",
        headline: {
          split: "grouped_by_district",
          mae: 0.512,
          rmse: 0.884,
          r2: 0.741,
          interval_coverage: 0.871,
          nominal_coverage: 0.85,
        },
      },
    ],
  }),
};
