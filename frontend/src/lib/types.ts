export type Role = "farmer" | "agro_officer" | "admin";

export interface Field {
  id: string;
  name: string;
  area_ha: number;
  crop: string;
  variety?: string | null;
  planting_date?: string | null;
  geojson?: string | null;
}

export interface NdviPoint {
  observed_on: string;
  ndvi: number;
  evi?: number | null;
  cloud_pct?: number | null;
  source: string;
}

export interface Citation {
  chunk_id: string;
  doc_id: string;
  title: string;
  source: string;
  snippet: string;
  score: number;
}

export interface ChatAnswer {
  answer: string;
  citations: Citation[];
  grounded: boolean;
  needs_officer: boolean;
  retrieved: number;
  latency_ms: number;
  session_id?: string | null;
}

export interface DiseasePrediction {
  id: string;
  label: string;
  confidence: number;
  topk: { label: string; prob: number }[];
  severity?: string | null;
  is_abstained: boolean;
  latency_ms?: number | null;
  model_version: string;
  advice?: string | null;
  gradcam_url?: string | null;
}

export interface YieldForecast {
  id: string;
  field_id: string;
  crop: string;
  season: string;
  year: number;
  predicted_t_ha: number;
  interval_lo?: number | null;
  interval_hi?: number | null;
  model_version: string;
}

export interface SchemeMatch {
  code: string;
  name: string;
  eligible: boolean;
  score: number;
  reasons: string[];
  missing_requirements: string[];
  apply_url?: string | null;
  benefit?: string | null;
}

export interface DiseaseHistoryItem {
  id: string;
  label: string;
  confidence: number;
  severity: string;
  abstained?: boolean;
  created_at: string;
  advice?: string | null;
}
