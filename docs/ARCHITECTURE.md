# Architecture

> Component views, data flows, schema and scaling notes for **Dhenu**.

---

## 1. Context view

```mermaid
graph TB
  subgraph Actors
    F[👨‍🌾 Farmer<br/>PWA / WhatsApp]
    O[🧑‍🔬 Agro officer<br/>KVK dashboard]
    A[🛠️ Admin / ML engineer]
    S[🏛️ State agri dept]
  end

  subgraph Dhenu
    API[API platform]
    ML[ML platform]
  end

  subgraph Data_Sources
    S2[Sentinel-2 L2A<br/>AWS Open Data]
    OM[Open-Meteo]
    PV[PlantVillage]
    DOC[Extension + scheme docs]
  end

  F --> API
  O --> API
  A --> API
  S --> API
  API --> ML
  ML --> S2 & OM & DOC & PV
```

## 2. Container view

```mermaid
graph TB
  subgraph Edge
    WEB[React 18 + TS + Vite<br/>Nginx-served SPA]
    WA[WhatsApp webhook]
  end

  subgraph Application
    NGX[Nginx<br/>TLS · gzip · routing]
    API[FastAPI<br/>2 workers · async]
    WS[WebSocket handler]
    WK[Celery worker<br/>geo · batch · notify]
    BT[Celery beat]
  end

  subgraph Data
    PG[(Postgres 16<br/>+ pgvector)]
    RD[(Redis 7<br/>cache + broker)]
    MN[(MinIO<br/>images · COGs)]
  end

  subgraph ML
    CLS[Disease classifier]
    YLD[Yield forecaster]
    GEO[Sentinel-2 processor]
    RAG[RAG advisor]
    SCH[Scheme matcher]
    REG[(Model registry)]
  end

  EXT[LLM provider<br/>optional]

  WEB --> NGX
  WA --> NGX
  NGX --> API
  API <--> WS
  API --> PG
  API --> RD
  API --> MN
  API --> CLS & YLD & RAG & SCH
  BT --> RD
  RD --> WK
  WK --> PG
  WK --> GEO
  GEO --> S2[Sentinel-2 COGs]
  RAG --> EXT
  CLS & YLD --> REG
```

## 3. Component responsibilities

| Component | Responsibility | Key file |
|---|---|---|
| `core.config` | Env-driven settings (12-factor) | `app/core/config.py` |
| `core.logging` | JSON logs + request-id context var | `app/core/logging.py` |
| `core.security` | Argon2id hashing, JWT issue/verify | `app/core/security.py` |
| `db.session` | Async engine, session dependency | `app/db/session.py` |
| `models.*` | 15 entities, JSONB + pgvector columns | `app/models/` |
| `api.deps` | `SessionDep`, `CurrentUser`, `AdminUser` guards | `app/api/deps.py` |
| `api.v1.*` | 26 REST operations + 1 WebSocket | `app/api/v1/` |
| `services.cache` | Redis + in-process LRU fallback | `app/services/cache.py` |
| `services.weather` | Open-Meteo agrometeorology client | `app/services/weather.py` |
| `services.storage` | MinIO/S3 with local-disk fallback | `app/services/storage.py` |
| `ml.registry` | Versioning, promotion, rollback, lazy load | `app/ml/registry.py` |
| `ml.calibration` | Temperature scaling, ECE | `app/ml/calibration.py` |
| `ml.gradcam` | Saliency for the CNN | `app/ml/gradcam.py` |
| `ml.features` | Shared feature engineering + FEATURE_ORDER | `app/ml/features.py` |
| `ml.inference.disease` | MobileNetV3 + TTA + calibration + Grad-CAM | `app/ml/inference/disease.py` |
| `ml.inference.yield_model` | LightGBM + conformal intervals | `app/ml/inference/yield_model.py` |
| `ml.inference.ndvi` | Sentinel-2 COG reading + zonal stats | `app/ml/inference/ndvi.py` |
| `ml.inference.rag` | Chunking, BM25, dense, RRF, rerank, grounded answer | `app/ml/inference/rag.py` |
| `ml.inference.schemes` | Rule DSL + propensity matching | `app/ml/inference/schemes.py` |
| `ml.training.*` | Reproducible training + calibration + export | `app/ml/training/` |
| `ml.eval.*` | Metrics, harness, CI gate | `app/ml/eval/` |
| `workers.*` | Celery app, beat schedule, idempotent tasks | `app/workers/` |

## 4. Data flow — disease scan

```mermaid
sequenceDiagram
  participant U as Farmer
  participant A as FastAPI
  participant R as Redis
  participant S as MinIO
  participant M as Classifier
  participant D as Postgres
  participant K as Celery

  U->>A: POST /disease/predict (multipart)
  A->>A: JWT + rate limit + ownership check
  A->>A: sha256(image)
  A->>D: lookup prediction by image hash
  alt cache hit
    D-->>A: stored prediction
    A-->>U: result (no inference)
  else miss
    A->>S: put original image
    A->>M: predict(bytes) [in threadpool]
    M->>M: 3 TTA views → averaged logits
    M->>M: temperature scaling
    M->>M: Grad-CAM (if not abstained)
    M-->>A: label, conf, topk, severity, cam
    A->>D: insert image + prediction
    alt severity ∈ {critical, high}
      A->>K: dhenu.notify.severe_disease_alert
    end
    A-->>U: result + advice + gradcam_url
  end
```

## 5. Data flow — advisor (RAG)

```mermaid
sequenceDiagram
  participant U as Farmer
  participant A as API
  participant I as HybridIndex
  participant X as Cross-encoder
  participant L as LLM (optional)
  participant D as Postgres

  U->>A: POST /advisor/ask {question, field_id, language}
  A->>D: load field context
  A->>I: search(question, k=20)
  I->>I: BM25 lexical scores
  I->>I: dense semantic scores
  I->>I: Reciprocal Rank Fusion (k=60)
  I->>X: rerank candidates
  X-->>I: rerank scores → top-6
  I-->>A: chunks + citations
  A->>L: grounded prompt (context + question + language)
  alt LLM available
    L-->>A: answer with [n] citations
  else LLM unavailable
    A->>A: extractive composer (deterministic, cited)
  end
  A->>D: persist user + assistant messages
  A-->>U: answer, citations, needs_officer
```

## 6. Data flow — nightly NDVI refresh

```mermaid
sequenceDiagram
  participant B as Celery beat
  participant K as Celery worker
  participant S2 as Sentinel-2 (AWS)
  participant D as Postgres

  B->>K: dhenu.ndvi.refresh_all (03:17)
  K->>D: load fields with geometry
  loop per field
    K->>K: centroid → UTM zone, lat band, MGRS square
    loop candidate scenes
      K->>S2: window-read B4/B8/B2/SCL COGs (/vsicurl)
      S2-->>K: pixels for the plot bbox only
      K->>K: SCL cloud mask → NDVI, EVI → zonal mean
    end
    K->>D: upsert NdviPoint (unique field_id+observed_on)
  end
  Note over K,D: idempotent — safe to retry
```

## 7. Schema

```mermaid
erDiagram
  USERS ||--o| FARMERS : "has profile"
  USERS ||--o{ AUDIT_LOGS : "acts"
  FARMERS ||--o{ FIELDS : owns
  FARMERS ||--o{ SCHEME_MATCHES : "matched"
  FIELDS ||--o{ SOIL_SAMPLES : "has"
  FIELDS ||--o{ NDVI_POINTS : "observed"
  FIELDS ||--o{ DISEASE_IMAGES : "photographed"
  FIELDS ||--o{ YIELD_FORECASTS : "forecast"
  DISEASE_IMAGES ||--|| DISEASE_PREDICTIONS : "produces"
  SCHEMES ||--o{ SCHEME_MATCHES : "matched by"
  CHAT_SESSIONS ||--o{ CHAT_MESSAGES : contains
```

### Key constraints

| Table | Constraint | Reason |
|---|---|---|
| `ndvi_points` | UNIQUE (field_id, observed_on) | nightly job is idempotent |
| `yield_forecasts` | UNIQUE (field_id, season, year) | re-forecast replaces rather than duplicates |
| `disease_images` | INDEX on sha256 | content-hash cache lookup |
| `scheme_matches` | INDEX on score | ranked eligibility list |
| `users` | UNIQUE (email), UNIQUE (phone) | identity |
| `audit_logs` | append-only | accountability |

### PII handling

- `farmers.aadhaar_hash` stores an **HMAC**, never the raw identifier.
- Every field access passes an ownership check (`field.farmer.user_id == user.id`)
  unless the caller is `agro_officer` / `admin`.
- `audit_logs` is append-only and records actor, action, entity, IP.
- Hard-delete for erasure requests (DPDP Act 2023 right to erasure) with the
  audit trail retained.

## 8. Middleware stack (order matters)

```
RequestContextMiddleware   → request id, latency header, structured access log
SimpleRateLimitMiddleware  → token bucket per client IP (skips /health, /metrics, /docs)
CORSMiddleware             → allow-listed origins
FastAPI router             → dependencies: JWT → RBAC → handler
```

## 9. Caching strategy

| Layer | Key | TTL | Rationale |
|---|---|---|---|
| Prediction cache | sha256(image) | forever | Same photo ⇒ same diagnosis; pure waste to re-infer |
| Model registry | name:version | process lifetime | Weights load once, not per request |
| NDVI cache | field + window | 24 h | Satellite revisit is ~5 days; nightly is enough |
| Retrieval cache | query hash | 1 h | Popular questions repeat heavily |
| Redis (shared) | any | — | Cross-instance cache; falls back to in-process LRU |
| Browser | TanStack Query | 30 s | Dashboard polls, not spams |

## 10. Failure modes & graceful degradation

| Failure | Behaviour | Code path |
|---|---|---|
| LLM provider down / not configured | Deterministic extractive answer, still cited | `rag.answer` → `ExtractiveComposer` |
| Redis down | In-process LRU cache | `services/cache.py` |
| MinIO down | Local-disk storage | `services/storage.py` |
| LightGBM missing | sklearn → physics-based prior | `yield_model._predict_raw` |
| Torch/CUDA OOM | CPU fallback, TTA disabled under load | `settings.enable_tta` |
| Sentinel scene unreadable | Skip scene, try next granule/month | `Sentinel2Processor.compute_field_stats` |
| Model below threshold | Abstain → escalate to officer | `disease.predict` |
| RAG coverage low | `needs_officer = True` | `rag.answer` |
| Open-Meteo down | Cached weather → zero-filled aggregates | `weather_client.daily` |

## 11. Scaling path

| Stage | Trigger | Change |
|---|---|---|
| 0 → 1 | Now | Single API container, 1 worker, managed Postgres |
| 1 → 10 | 1k DAU | 2–4 API replicas, Celery split by queue, Redis Sentinel, MinIO → S3, CDN for images |
| 10 → 100 | 10k DAU | Postgres read replicas for dashboard reads, pgvector + HNSW index for retrieval, ONNX + quantised CPU inference, GPU inference node, k6-driven autoscaling |
| 100 → 1000 | 100k DAU | Multi-region, event bus (Kafka) for pipeline events, feature store, feature-flag service, model gateway with per-tenant routing, Tiered storage for raw imagery |

## 12. Security posture

- Argon2id (memory-hard) password hashing; PBKDF2 fallback if unavailable
- JWT access (60 min) + refresh (30 days), typed tokens (`type` claim checked)
- Role guards via `require_roles(...)` on every privileged route
- Upload cap 12 MB, content-type recorded, images stored outside the web root
- Bandit (SAST) + pip-audit (dependency CVEs) in CI
- Secrets only via environment; `secret_key` must be overridden in prod
- No raw Aadhaar/PAN ever persisted
