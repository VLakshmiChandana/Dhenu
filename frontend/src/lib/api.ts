import type {
  ChatAnswer,
  DiseaseHistoryItem,
  DiseasePrediction,
  Field,
  NdviPoint,
  SchemeMatch,
  YieldForecast,
} from "./types";

import { mock } from "./mock";

const BASE = import.meta.env.VITE_API_BASE ?? "";
/** Demo mode: serve realistic fixtures so the UI runs with no backend. */
export const DEMO = import.meta.env.VITE_DEMO === "true";

let accessToken: string | null = localStorage.getItem("dhenu.access_token");

export function setToken(token: string | null) {
  accessToken = token;
  if (token) localStorage.setItem("dhenu.access_token", token);
  else localStorage.removeItem("dhenu.access_token");
}

export function getToken() {
  return accessToken;
}

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  if (!(init.body instanceof FormData) && init.body !== undefined) {
    headers.set("Content-Type", "application/json");
  }
  if (accessToken) headers.set("Authorization", `Bearer ${accessToken}`);

  const res = await fetch(`${BASE}${path}`, { ...init, headers });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = body?.detail ?? detail;
    } catch {
      /* non-json error body */
    }
    throw new ApiError(res.status, typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  if (res.status === 204) return undefined as T;
  return (await res.json()) as T;
}

export const api = {
  __demo: DEMO,
  login: (email: string, password: string) =>
    DEMO
      ? Promise.resolve({ access_token: "demo-token", refresh_token: "demo-refresh" })
      :
    request<{ access_token: string; refresh_token: string }>("/api/v1/auth/login", {
      method: "POST",
      body: JSON.stringify({ email, password }),
    }),
  register: (body: Record<string, unknown>) =>
    request<{ access_token: string }>("/api/v1/auth/register", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  me: () => request<{ id: string; full_name: string; email: string; role: string }>("/api/v1/auth/me"),
  profile: () =>
    DEMO
      ? Promise.resolve(mock.profile() as { farmer: Record<string, unknown>; fields: Field[] })
      : request<{ farmer: Record<string, unknown>; fields: Field[] }>("/api/v1/farmers/me"),
  fields: () => (DEMO ? Promise.resolve(mock.fields()) : request<Field[]>("/api/v1/farmers/fields")),
  ndvi: (fieldId: string) =>
    DEMO ? Promise.resolve(mock.ndvi()) : request<NdviPoint[]>(`/api/v1/farmers/fields/${fieldId}/ndvi`),
  diseaseHistory: () =>
    DEMO ? Promise.resolve(mock.diseaseHistory()) : request<DiseaseHistoryItem[]>("/api/v1/disease/history"),
  predictDisease: (file: File, fieldId?: string) => {
    if (DEMO) {
      void file;
      void fieldId;
      return Promise.resolve(mock.predictDisease());
    }
    const fd = new FormData();
    fd.append("image", file);
    if (fieldId) fd.append("field_id", fieldId);
    return request<DiseasePrediction>("/api/v1/disease/predict", { method: "POST", body: fd });
  },
  forecast: (fieldId: string, season?: string) =>
    DEMO
      ? Promise.resolve(mock.forecast(fieldId))
      : request<YieldForecast>(`/api/v1/yield/forecast?field_id=${fieldId}${season ? `&season=${season}` : ""}`, {
          method: "POST",
        }),
  schemes: () => (DEMO ? Promise.resolve(mock.schemes()) : request<SchemeMatch[]>("/api/v1/schemes/match")),
  ask: (question: string, fieldId?: string, language = "en") =>
    DEMO
      ? Promise.resolve(mock.ask())
      : request<ChatAnswer>("/api/v1/advisor/ask", {
          method: "POST",
          body: JSON.stringify({ question, field_id: fieldId, language }),
        }),
  adminModels: () =>
    DEMO ? Promise.resolve(mock.adminModels()) : request<{ models: unknown[] }>("/api/v1/admin/models"),
  adminStats: () =>
    DEMO ? Promise.resolve(mock.adminStats()) : request<Record<string, number>>("/api/v1/admin/stats"),
  escalations: () =>
    DEMO
      ? Promise.resolve([])
      : request<{ id: string; question: string; answer: string; created_at: string; user_id: string | null }[]>(
          "/api/v1/admin/escalations",
        ),
  evaluations: () =>
    DEMO
      ? Promise.resolve(mock.evaluations())
      : request<{ results: { file: string; version?: string; headline: Record<string, unknown> }[] }>(
          "/api/v1/evaluations",
        ),
};
