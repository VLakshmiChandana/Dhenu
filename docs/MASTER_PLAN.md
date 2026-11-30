# Dhenu — Complete Project Blueprint

> **Multimodal Crop Intelligence for Indian Farmers**
> Disease detection · Yield forecasting · Satellite NDVI · Grounded agronomy advisor · Scheme eligibility

This is the full plan: why this project, how it is built, in what order, how it is
evaluated, how it is packaged for recruiters, and how it answers system-design
interview questions. Every code path referenced here already exists in this repo.

---

## 1. TL;DR

| | |
|---|---|
| **What** | An AI platform that tells a farmer what disease is killing their crop, how much they will harvest, whether their field is stressed from space, what to spray, and which government scheme they are eligible for. |
| **Why it is a killer portfolio project** | Real ML in the core (not an API wrapper), free real-world data (satellite + weather), a production-grade backend, and a measurable evaluation harness that gates model regressions in CI. |
| **Stack** | Python 3.11 · FastAPI · SQLAlchemy 2 (async) · Postgres + pgvector · Redis · Celery · PyTorch · LightGBM · React + TS |
| **Scale** | 5 ML models, 15 DB entities, 26 REST operations, 1 WebSocket, 3 worker queues, full CI with a model-regression gate |
| **Timeline** | ~10 weeks at 3–4 h/day (phases below are independent and shippable in any order) |
| **Zero-cost data** | Sentinel-2 via AWS Open Data, Open-Meteo, PlantVillage, public scheme documents |

---

## 2. Idea selection — why not the usual projects

Five candidate ideas were scored on the axes that actually matter for a
portfolio + placement project. The winner is **Dhenu**.

| Idea | Real ML depth | India impact | Interview value | Finish risk | Verdict |
|---|---|---|---|---|---|
| **Dhenu — crop intelligence** (chosen) | **9/10** — CV classifier, GBDT forecaster, geospatial pipeline, hybrid RAG | **9/10** — affects real income | **9/10** — streaming, caching, eval gating, async workers | **Low** — all data is free & public | ✅ **Winner** |
| Indic meeting intelligence (ASR + diarization) | 9/10 | 7/10 | 8/10 | **High** — needs fine-tuned Whisper, GPU, scarce Indic speech data | ❌ too risky |
| Doc/contract intelligence (invoice + GST reconciliation) | 6/10 | 6/10 | 7/10 | Low | ⚠️ commodity, looks like a wrapper |
| Legal-research assistant (statutes + citation graph) | 8/10 | 8/10 | 8/10 | **Medium** — corpus acquisition + legal nuance | ⚠️ interesting but heavy |
| EduSense — classroom analytics | 8/10 | 9/10 | 7/10 | **High** — no real classroom data | ❌ data-blocked |

**Why the winner wins**

1. **The ML is genuinely the product.** Four independent models, each with a
   training script, an evaluation harness and a documented failure mode. An
   interviewer can ask "how do you know the model is good?" and the answer is
   *a CI job that fails the build*.
2. **Free, real, large-scale data.** Sentinel-2 gives ~1.4 PB of 10 m imagery
   with no API key and no signup. Open-Meteo gives historical agrometeorology
   for any coordinate. PlantVillage gives 54 000 labelled leaf images. This
   removes the single biggest risk in any ML project: *"I could not get data."*
3. **It demonstrates breadth.** Geospatial + computer vision + time-series
   regression + information retrieval + LLM grounding + a reactive backend —
   five different engineering disciplines in one coherent system.
4. **It is explainable to a non-ML interviewer.** "The satellite says this field
   is stressed, the leaf photo says blight, the weather model says it will rain
   in 3 days, so here is the spray schedule" — a farmer, a CTO and a professor
   all understand that sentence.

---

## 3. Problem, users, and the honest value proposition

### Users

| Persona | Need | Feature that serves it |
|---|---|---|
| **Smallholder farmer** (≤ 2 ha) | "Is my crop dying? What do I spray? Do I qualify for PM-KISAN?" | Disease scan, advisor chat, scheme matcher |
| **Agri extension officer (KVK)** | "Which villages have an outbreak right now?" | Dashboard heatmap, NDVI stress map, disease trends |
| **State agri dept** | "Where will yield fall below the MSP procurement target?" | Yield forecast per field/season |
| **Input dealer / FPO** | "Which fields are about to need fertiliser?" | Yield + NDVI + season signals |

### The problem, stated honestly

Agricultural extension in India is a **1-extension-officer-to-1,000-farmers**
problem. Smartphone-based tools exist but they fail on three counts:

1. **They are English-first** — the farmer's most valuable information
   ("Hold 2.5 g/L of Mancozeb") is unusable in the field.
2. **They hallucinate** — a confident wrong pesticide recommendation can cost a
   farmer an entire season's income.
3. **They ignore the field's actual state** — advice from a photo alone misses
   that the field is water-stressed, or that rain is due in 3 days.

### Dhenu's three design commitments

1. **Abstain over guess.** Below a calibrated confidence threshold the model
   refuses to answer and routes the case to a human. (Implemented:
   `abstain_threshold` + temperature calibration + risk-coverage curve.)
2. **Every answer is cited.** No claim reaches the farmer without a source
   document. (Implemented: RRF retrieval + grounded prompt + citation list.)
3. **Every recommendation is field-aware.** The advisor receives crop, variety,
   area, sowing date, growth stage, soil and the last NDVI as context.

---

## 4. Feature roadmap

### MVP (Week 3–4) — a farmer can actually use it
- Register / login, farmer profile, field registry with plot boundary
- Upload leaf photo → disease + confidence + remediation text
- Scheme eligibility with human-readable reasons
- Simple dashboard: fields, latest NDVI, recent diagnoses

### v1 (Week 5–7) — the ML depth becomes visible
- Grad-CAM saliency overlay
- Yield forecast with conformal prediction interval
- Sentinel-2 NDVI/EVI pipeline (nightly Celery job, cloud-masked zonal stats)
- Multilingual grounded advisor (EN/HI/KN/TE) with streaming WebSocket
- Model registry with staging → prod promotion and rollback

### v2 (Week 8–10) — the "full scale" layer
- Human-in-the-loop review queue (low-confidence images → agronomist → active
  learning loop → retrain)
- Agro-officer dashboard: village heatmap, outbreak alerts, NDVI stress map
- Drift monitoring (PSI on feature distributions) + evaluation dashboards
- WhatsApp bot interface (Twilio sandbox) and offline PWA
- Audit trail, DPDP-Act-aligned consent, PII minimisation (HMAC'd Aadhaar)

### v3 (post-project, real-product scope)
- Marketplace + Razorpay payments for input delivery
- Multi-tenant state agri-department SaaS
- ONNX export + quantised CPU-only inference for low-end phones
- Model registry → MLflow, metrics → Prometheus/Grafana

---

## 5. System architecture

```mermaid
graph TB
    subgraph Client
        A[React + TS PWA]
        B[WhatsApp / IVR bot]
    end

    subgraph Edge
        N[Nginx TLS + rate limit]
    end

    subgraph API
        F[FastAPI<br/>async · JWT · RBAC]
        W[WebSocket /advisor/stream]
    end

    subgraph Async
        R[(Redis<br/>cache + broker)]
        C[Celery workers<br/>geo · batch · notify]
        B2[Celery beat<br/>cron schedule]
    end

    subgraph Data
        P[(Postgres + pgvector)]
        M[(MinIO / S3<br/>images · COGs)]
    end

    subgraph ML
        M1[Disease classifier<br/>MobileNetV3 + TTA + temp-calibration + Grad-CAM]
        M2[Yield forecaster<br/>LightGBM + split-conformal]
        M3[Sentinel-2 processor<br/>rasterio /vsicurl · cloud mask · zonal stats]
        M4[RAG advisor<br/>BM25 + dense → RRF → cross-encoder → grounded LLM]
        M5[Scheme matcher<br/>rule DSL + uptake propensity]
        REG[Model registry<br/>staging / prod / rollback]
    end

    subgraph External
        S2[AWS Open Data<br/>Sentinel-2 L2A]
        OM[Open-Meteo<br/>agrometeorology]
        LLM[OpenAI-compatible LLM<br/>optional · graceful fallback]
    end

    A --> N --> F
    B --> N
    F <--> W
    F --> P
    F --> R
    F --> M
    F --> M1 & M2 & M4 & M5
    C --> M3
    B2 --> C
    C --> P & M
    M --> M1 & M2 & M4 & M5
    M3 --> S2
    F --> OM
    M4 --> LLM
    M1 & M2 --> REG
```

### Request paths worth being able to explain

**Disease scan (the hot path)**

```
POST /disease/predict (multipart)
  → rate-limit + JWT + field ownership check
  → SHA-256 of image → cache hit? return stored prediction (0 extra inference)
  → MinIO put (original)  →  Celery/notifications not needed yet
  → asyncio.to_thread(classifier.predict)   # keeps the event loop free
        → MobileNetV3 forward, 3 TTA views averaged
        → temperature scaling (calibrated)
        → confidence < 0.55 ⇒ ABSTAIN
        → Grad-CAM overlay written back to MinIO
  → DiseaseImage + DiseasePrediction rows
  → severity ∈ {critical, high} ⇒ Celery task notifies the officer
  → JSON {label, confidence, topk, severity, advice, gradcam_url}
```

**Advisor (the interesting path)**

```
POST /advisor/ask
  → build field context (crop, variety, area, sowing date, growth stage)
  → HybridIndex.search(query, k=20)
        BM25 lexical  ─┐
                       ├→ Reciprocal Rank Fusion (k=60)
        dense semantic ┘
        → cross-encoder rerank (mmarco-mMiniLM) → top-6 chunks
  → grounded prompt (answer ONLY from context, cite [n], never invent schemes)
  → LLM unavailable? → extractive composer (deterministic, still cited)
  → needs_officer = (no hits) or (top score < threshold)
  → persist ChatMessage with citations + latency for later analysis
```

**NDVI refresh (the batch path)**

```
Celery beat (03:17 daily)
  → for each field: read GeoJSON polygon
  → derive MGRS tile (zone / lat band / 100 km square) from centroid
  → for each candidate scene: open B4/B8/B2/SCL COGs via /vsicurl
      (rasterio window-reads only the plot's bounding box - never downloads
       the 1 GB scene)
  → SCL cloud mask (clear = {3,7,8,9,10,11})
  → NDVI = (B8-B4)/(B8+B4),  EVI = 2.5(B8-B4)/(B8+6B4+7.5B2)
  → zonal mean over the polygon, cloud% recorded
  → upsert NdviPoint (unique on field_id + observed_on) — idempotent
```

---

## 6. The ML core — five models, each with an evaluation story

### 6.1 Crop disease classifier
**File:** `backend/app/ml/inference/disease.py` · **Train:** `app/ml/training/train_disease.py`

| Aspect | Decision | Why |
|---|---|---|
| Backbone | MobileNetV3-Small (ImageNet pretrained) | MobileNetV3-Small is ~2.4 M params — runs on a ₹6,000 Android and in ~40 ms on CPU. A ResNet-50 would score ~1 % higher and be 10× slower — wrong trade for a phone-first product. |
| Classes | PlantVillage 38 classes (14 crops × healthy/disease) | Public, 54 k images, zero licence friction |
| Loss | Class-weighted CE + label smoothing 0.05 | PlantVillage is long-tailed; unweighted CE produces a model that never predicts a rare disease |
| Augmentation | RandomResizedCrop, flips, rotate, **ColourJitter**, blur, JPEG-ish noise, RandomErasing | Lab photos ≠ field photos. Colour jitter is the single most important augmentation for this domain (sunlight, camera WB, shade) |
| TTA | h-flip + 2 scales, averaged logits | +1–2 % top-1 for 1.6× cost — toggleable so it can be disabled under load |
| Calibration | **Temperature scaling** on a held-out calibration split (Guo et al. 2017) | Raw softmax is over-confident. Calibration is what makes a 0.85 threshold *mean* something, and it makes ECE (Expected Calibration Error) a meaningful metric |
| Explainability | **Grad-CAM** overlay | A farmer must be able to see *which part of the leaf* triggered the diagnosis, or they will not trust it |
| Abstention | `confidence < 0.55 ⇒ escalate` | A confident wrong answer costs a season. Refusing is a feature, not a failure |
| Metrics | macro-F1, per-class P/R, confusion matrix, ECE, **risk-coverage curve** | Accuracy alone hides the rare-disease failures that matter most |

**Reported numbers must be produced by the harness, never typed by hand.**

### 6.2 Yield forecaster with conformal intervals
**File:** `app/ml/inference/yield_model.py` · **Train:** `app/ml/training/train_yield.py`

- Features: 10 agrometeorology aggregates (GDD, precipitation total & wet days,
  ET₀, radiation, humidity, wind) + 5 NDVI curve-shape features (mean, max,
  slope, std, area) + 7 soil features + crop one-hots + phenology (days since
  sowing, sin/cos of sowing month) + area.
- Model: **LightGBM** (falls back to sklearn `HistGradientBoosting` → a
  physics-based prior, so the endpoint never 500s).
- **Leakage control** (the #1 mistake in yield models): features are sliced to
  `as_of` before fitting, and the test split is **temporal** — train on years
  ≤ Y−2, test on the last 2 years. A random split would leak season information
  and inflate R².
- **Split-conformal intervals**: residuals on a calibration slice → quantile
  q → `[ŷ ± q]`. This gives a **distribution-free** coverage guarantee
  (≥ 1−α = 85 %) with no assumption on the error distribution. A farmer gets a
  range, not a false-precision point estimate.
- Reports MAE, RMSE, R², MAPE, **bias** (systematic over/under-prediction
  matters for procurement planning) and interval coverage.

### 6.3 Sentinel-2 NDVI/EVI pipeline
**File:** `app/ml/inference/ndvi.py`

- **No API key, no signup**: `sentinel-s2-l2a` on AWS Open Data.
- **No full-scene download**: rasterio's `/vsicurl` driver reads COG tiles
  lazily; we window-read only the plot's bounding box. A 10 m B8 COG over a
  1 ha plot is a few hundred KB, not a 1 GB scene.
- Tile derivation from a centroid: UTM zone → latitude band → MGRS 100 km
  square letter pair → year/month/granule path.
- Cloud masking via the **SCL** band (Scene Classification Layer):
  `clear = {3, 7, 8, 9, 10, 11}`, everything else is dropped; `cloud_pct` is
  recorded so the model can learn to distrust noisy observations.
- Outputs `NdviPoint` rows with a unique constraint on `(field_id, observed_on)`
  → the nightly job is **idempotent** and safe to retry.

### 6.4 Grounded multilingual RAG advisor
**File:** `app/ml/inference/rag.py`

| Stage | Implementation | Why |
|---|---|---|
| Chunking | Sentence-aware, 900 chars, 150 overlap | Never cut mid-sentence — broken sentences retrieve badly |
| Lexical | BM25 (Okapi, k1 = 1.5, b = 0.75), hand-implemented | Catches exact terms dense models miss: "PAWC", "Kharif Z-71", "FYM 25 t/ha" |
| Semantic | sentence-transformers multilingual encoder | Catches paraphrase: "how do I stop the leaves drying" ↔ "drought stress management" |
| Fusion | **Reciprocal Rank Fusion** (k = 60) | Training-free, needs no score normalisation between BM25 and cosine space, no extra training |
| Rerank | Cross-encoder (`mmarco-mMiniLMv2-L12-H384-v1`) | Bi-encoder recall → cross-encoder precision; the single biggest retrieval quality win |
| Generation | Grounded system prompt, OpenAI-compatible endpoint | Answer only from context, cite `[n]`, never invent scheme names or doses, respond in the requested language |
| Fallback | Deterministic extractive composer | The system still returns a **cited** answer with no LLM configured — which is also what makes CI hermetic |
| Escalation | `needs_officer` when coverage is low | Turns "I don't know" into a workflow, not a dead end |

Retrieval quality is measured with **Recall@5, MRR@5, nDCG@5** against a
golden query→chunk set (`app/ml/eval/harness.py`).

### 6.5 Scheme eligibility matcher
**File:** `app/ml/inference/schemes.py`

- A tiny JSON rule DSL (`all` / `any`, operators `<, <=, >, >=, ==, !=, in,
  not_in, contains`) so an extension officer can maintain eligibility rules
  without touching Python.
- **Missing data is not a failure** — an unknown value produces a
  "missing_requirement" instead of a rejection. Penalising a farmer for
  missing paperwork is both wrong and unfair.
- A **propensity score** (how likely is this farmer to actually complete the
  application) is layered on top: hard eligibility × propensity. That is what
  turns "you are eligible" into "you are eligible, and here is exactly what to
  do next" — the difference between a form and a product.
- Every decision carries a human-readable `reasons` list.

---

## 7. Data sources (all free, all legal)

| Dataset | Source | What for | Link |
|---|---|---|---|
| PlantVillage | Kaggle / original GitHub | Disease classifier (38 classes) | github.com/spMohanty/PlantVillage |
| Sentinel-2 L2A | AWS Open Data | NDVI, EVI, cloud mask | registry.opendata.aws/sentinel-2-l2a-cogs |
| Open-Meteo | api.open-meteo.com | Agrometeorology + ET₀ (no key) | open-meteo.com/en/docs |
| Agrometeorology (IMD) | imd.gov.in (scraped PDFs) | Ground-truth weather for validation | imd.gov.in |
| Scheme documents | pmkisan.gov.in, fasal Bima, state portals | RAG corpus | — |
| Agri extension docs | KVK / ICAR PDFs, agritech.tnau.ac.in | RAG corpus | agritech.tnau.ac.in |
| Soil samples | ICAR / state labs (CSV) | Yield model features | — |
| District yield history | data.gov.in (Ministry of Agriculture) | Yield model training labels | data.gov.in |

> **Legal note:** only use open-data / CC-licensed sources. Do not scrape sites
> whose ToS forbids it (Indian Kanoon, for example). This is also an interview
> question: *"how did you handle data licensing?"*

---

## 8. Backend surface

### Layers
- **API** — FastAPI, async SQLAlchemy 2.0, Pydantic v2 settings
- **Auth** — JWT access + refresh, Argon2id (PBKDF2 fallback), role-based
  guards (`farmer` / `agro_officer` / `admin`)
- **Async** — Celery + Redis: `geo`, `batch`, `notify` queues, late acks,
  prefetch = 1, time limits, beat cron schedule
- **Storage** — MinIO (S3-compatible) for images, local-disk fallback
- **Observability** — structured JSON logs with a request-id context var,
  Prometheus `/metrics`, per-request latency header, audit table

### Endpoints (30+)

| Group | Endpoints |
|---|---|
| `auth` | register · login · refresh · me |
| `farmers` | profile · create/list/get field · add/list soil · NDVI series |
| `disease` | predict (multipart) · history |
| `yield` | forecast · history |
| `advisor` | ask · **WebSocket stream** |
| `schemes` | match |
| `admin` | list models · promote · rollback · stats · audit |
| `files` | object fetch (Grad-CAM, images) |
| `ops` | health · metrics · openapi |

### Database (15 tables)

```
users ──1:1── farmers ──1:N── fields ──1:N── soil_samples
                                 │
                                 ├──1:N── ndvi_points      (unique field+date)
                                 ├──1:N── disease_images ──1:1── disease_predictions
                                 └──1:N── yield_forecasts (unique field+season+year)

schemes ──1:N── scheme_matches
chat_sessions ──1:N── chat_messages
model_registry      audit_logs
```

Design notes: no soft-delete on farmer data (DPDP-style erasure is a real
requirement, so we hard-delete PII and keep an append-only `audit_logs` trail);
`aadhaar_hash` stores an HMAC, never the raw ID; every ML write is versioned by
`model_name` + `model_version` so any prediction can be reproduced.

---

## 9. Repository layout

```
dhenu/
├── backend/
│   ├── app/
│   │   ├── core/          config · logging · security
│   │   ├── db/            session · types (pgvector w/ fallback)
│   │   ├── models/        15 SQLAlchemy entities
│   │   ├── schemas/       Pydantic v2 request/response models
│   │   ├── api/v1/        auth · farmers · disease · yield · advisor · schemes · admin · files
│   │   ├── services/      cache · weather · storage
│   │   ├── ml/
│   │   │   ├── registry.py       versioning, promotion, rollback
│   │   │   ├── calibration.py    temperature scaling, ECE
│   │   │   ├── gradcam.py        saliency
│   │   │   ├── features.py       shared feature engineering
│   │   │   ├── inference/        disease · yield_model · ndvi · rag · schemes
│   │   │   ├── training/         train_disease · train_yield
│   │   │   └── eval/             metrics · harness · run_gate
│   │   ├── workers/       celery_app · tasks
│   │   └── main.py        factory, middleware, lifespan
│   ├── tests/             34 tests (all passing)
│   ├── Dockerfile · pyproject.toml · requirements.txt
├── frontend/
│   ├── src/{pages,components,lib}   React + TS + Vite + Recharts
│   └── Dockerfile
├── infra/                 docker-compose (6 services) · nginx.conf
├── docs/                  MASTER_PLAN · ARCHITECTURE · INTERVIEW_PREP · EVAL_PLAN
├── data/                  notebooks · golden sets
├── scripts/               seed_demo.py · bootstrap.sh
└── .github/workflows/ci.yml
```

---

## 10. Milestone plan

Each phase ends with something **demonstrable**. Acceptance criteria are
objective — if you cannot show it, the phase is not done.

### Phase 0 — Foundations (Week 1)
- [ ] Repo, Docker Compose (postgres+pgvector, redis, minio, api, worker, beat)
- [ ] CI: ruff → mypy → pytest → docker build
- [ ] Auth: register/login/refresh, RBAC, structured logging
- [ ] Model registry skeleton + `scripts/seed_demo.py`
- **Demo:** `curl` the API, sign up, log in, get a token

### Phase 1 — Data spine (Week 2)
- [ ] Field registry + GeoJSON plot boundary capture (draw on the SVG map)
- [ ] Soil sample CRUD
- [ ] Open-Meteo client + `aggregate_weather` feature builder
- [ ] Sentinel-2 processor: single scene → NDVI/EVI on one real plot
- **Demo:** one field shows a real NDVI number from real imagery

### Phase 2 — Disease model (Week 3)
- [ ] PlantVillage download + class-folder scan
- [ ] `train_disease.py`: weighted loss, augmentation, early stop on macro-F1
- [ ] Temperature calibration on a held-out split; report ECE
- [ ] `evaluate_classifier` harness + golden JSONL set (200 images, hand-checked)
- [ ] CI gate wired: candidate must beat `data/golden/baseline.json`
- [ ] Grad-CAM overlay + abstention + remediation text
- **Demo:** upload 20 field photos → correct label, correct abstention behaviour

### Phase 3 — Yield model (Week 4)
- [ ] Assemble training table: weather + NDVI + soil + label (district yield)
- [ ] `train_yield.py` with **temporal** split + conformal calibration
- [ ] Backtest on the last 2 years; report MAE/RMSE/R²/MAPE/bias + coverage
- [ ] Feature-contribution export (LightGBM gain) → shown in the UI
- **Demo:** forecast for a real field with a calibrated interval

### Phase 4 — RAG advisor (Weeks 5–6)
- [ ] Build the corpus: 200+ extension docs + 40 scheme documents, cleaned
- [ ] Sentence-aware chunking → HybridIndex → BM25 + dense + RRF + rerank
- [ ] Grounded prompt + citation extraction + `needs_officer` escalation
- [ ] Golden query set (50 questions) → Recall@5, MRR@5, nDCG@5
- [ ] WebSocket streaming + multilingual (EN/HI/KN/TE)
- **Demo:** ask in Kannada, get a cited answer, see the escalation path

### Phase 5 — Product surface (Weeks 7–8)
- [ ] Dashboard: NDVI chart, stress map, recent diagnoses
- [ ] Disease scan page with Grad-CAM and confidence bar
- [ ] Yield page with the prediction-interval visualisation
- [ ] Scheme matcher with reasons + missing requirements
- [ ] Admin: model registry, promote, rollback, stats, audit log
- **Demo:** a 4-minute end-to-end story: scan → diagnose → forecast → advise → scheme

### Phase 6 — Production hardening (Week 9)
- [ ] Caching: image-hash prediction cache, NDVI cache, retrieval cache
- [ ] Rate limiting, request ids, structured logs, Prometheus metrics
- [ ] Drift monitoring (PSI on feature distributions) + alert
- [ ] Security pass: input validation, signed URLs, PII minimisation, audit
- [ ] Load test with `k6` → report p50/p95/p99 and throughput
- **Demo:** a load-test report and a before/after latency graph from caching

### Phase 7 — Portfolio & placement (Week 10)
- [ ] README with architecture diagram, results table, live demo, 60-second GIF
- [ ] Project report (college format): abstract → methodology → results → refs
- [ ] 3-minute demo video (Loom) with a real story, not a feature tour
- [ ] Blog series (5 posts): one per ML subsystem
- [ ] LinkedIn post + one-page case study PDF
- [ ] Mock interview: 20 questions rehearsed (see `docs/INTERVIEW_PREP.md`)
- **Demo:** send the repo link to a recruiter and a professor

---

## 11. System-design interview map

Every box below is implemented in this repo — that is the point.

| Question | Where it lives | How to answer it |
|---|---|---|
| "How do you handle a spike in image uploads?" | `SimpleRateLimitMiddleware` | Token bucket per client + queue offload to Celery; inference is CPU-bound so it runs in `asyncio.to_thread` to keep the event loop free |
| "How do you avoid recomputing the same prediction?" | `disease.py` predict route | SHA-256 content hash → DB lookup before inference; a re-uploaded photo is a cache hit |
| "How do you serve 5 models without reloading per request?" | `ml/registry.py` | Lazy singleton load, `prod` and `staging` side by side, instant rollback, disk-persisted promotion state |
| "What if the model degrades in production?" | `ml/eval/run_gate.py` + drift | CI gate blocks a regressioning model; nightly eval + PSI drift monitor in prod; rollback is one API call |
| "How do you make the RAG trustworthy?" | `ml/inference/rag.py` | RRF fusion + cross-encoder rerank, grounded prompt with citations, low-coverage → human escalation, retrieval metrics on a golden set |
| "How do you keep latency low for a 1.4 PB satellite catalogue?" | `ml/inference/ndvi.py` | Window-read COGs over `/vsicurl` (range requests) instead of downloading scenes; ~100 KB per plot instead of ~1 GB |
| "How do you make the batch job safe to retry?" | `workers/tasks.py` | `acks_late`, `reject_on_worker_lost`, unique `(field_id, observed_on)` constraint → the upsert is idempotent |
| "How do you handle a multi-language user base?" | `rag.py` | Multilingual dense encoder + BM25 over mixed-script tokens; answer language is a prompt parameter; UI offers EN/HI/KN/TE |
| "How do you prevent data leakage in the yield model?" | `train_yield.py` | Temporal split (train ≤ Y−2, test on last 2 years) + as-of feature slicing; random split would inflate R² |
| "How do you give a farmer a *range* instead of a false number?" | `yield_model.py` | Split-conformal calibration → distribution-free 85 % coverage guarantee |
| "How do you know the model is calibrated?" | `calibration.py` | Temperature scaling on a held-out split; ECE reported; risk-coverage curve plotted |
| "How do you protect farmer PII?" | `models/user.py`, `audit.py` | HMAC'd identifiers, no raw Aadhaar, append-only audit log, RBAC on every field access, DPDP-aligned consent |
| "How would you scale to 100k farmers?" | `infra/docker-compose.yml` | Stateless API behind a load balancer; Postgres read replicas for the dashboard; pgvector + HNSW for retrieval scale-out; Celery + SQS for jobs; CDN for images |

---

## 12. Production-readiness checklist

- [ ] Secrets in env, never in code; `secret_key` validated on boot in prod
- [ ] Argon2id password hashing; JWT refresh rotation
- [ ] Rate limiting on inference + auth endpoints
- [ ] Max upload size (12 MB) and content-type validation
- [ ] Structured logs with request correlation IDs
- [ ] Prometheus metrics: latency histograms, error rates, queue depth
- [ ] Health + readiness probes
- [ ] Model versioning and instant rollback
- [ ] CI gate on model quality
- [ ] Database migrations via Alembic (never `create_all` in prod)
- [ ] PII minimisation + audit trail
- [ ] Dependency scanning (pip-audit) + SAST (bandit) in CI
- [ ] Graceful degradation: no LLM → extractive answers; no MinIO → local disk; no Redis → local LRU; no LightGBM → sklearn → prior

---

## 13. Portfolio packaging — what actually gets you hired

**A repo gets you a callback. A story gets you the job.** Do all of these:

1. **README first 200 lines** — problem, one diagram, one results table, one
   GIF, "how to run in 2 minutes", and the evaluation table. A recruiter
   spends ~90 seconds here.
2. **Results table with real numbers** — from your own harness, including the
   failure cases. *"macro-F1 0.87 on the golden set; the model abstains on 14 %
   of images and we route those to humans"* is a far stronger line than
   *"94 % accuracy"* — because it shows you understand the tradeoff.
3. **A 3-minute demo video** with a story, not a feature tour: *a farmer in
   Mandya uploads a leaf photo → sees blight at 91 % with a saliency overlay →
   asks "can I spray now?" → advisor says rain in 3 days, wait, and here is the
   dose → advisor shows he is eligible for PM-KISAN*.
4. **Five blog posts** (one per ML subsystem). This is the highest-ROI item on
   the list: it proves you *understand* what you built, and recruiters read it.
5. **The college report** — abstract, literature survey (cite 15+ papers),
   methodology, architecture, results tables, conclusion, references,
   appendices (prompts, dataset card, model card).
6. **A model card and a dataset card** — the single most "senior" artefact you
   can produce, and almost nobody does it.
7. **GitHub hygiene** — topics, a pinned README, a `docs/` folder, a
   `CONTRIBUTING.md`, meaningful commit messages, and a linked demo.
8. **One clean line in the README for every interview topic you can defend.**

---

## 14. Interview preparation — 20 questions

The full script with model answers is in `docs/INTERVIEW_PREP.md`. The short list:

1. Walk me through the architecture in 2 minutes.
2. Why MobileNetV3 and not ResNet? *(latency on ₹6k phones, 2.4 M params)*
3. How do you know the model is calibrated? *(temperature scaling, ECE)*
4. What is the abstention threshold and how did you pick it? *(risk-coverage curve)*
5. Why macro-F1 and not accuracy? *(long tail: rare diseases matter most)*
6. How do you prevent leakage in the yield model? *(temporal split, as-of features)*
7. What is conformal prediction and why does a farmer need it? *(distribution-free coverage)*
8. BM25 vs dense — when does each win? *(exact terms vs paraphrase)*
9. What is RRF and why not score fusion? *(no normalisation needed, training-free)*
10. How do you stop the LLM hallucinating pesticide doses? *(grounded prompt + citations + escalation)*
11. How do you read Sentinel-2 without downloading a gigabyte? *(COG range reads via /vsicurl)*
12. How do you cloud-mask? *(SCL band classes)*
13. How do you deploy a new model safely? *(registry staging → prod → rollback)*
14. How would you scale to 100k farmers?
15. What happens if the weather API is down? *(degrade to cached + prior model)*
16. How do you keep farmer PII safe? *(HMAC, RBAC, audit, DPDP)*
17. How do you know the model still works in production? *(nightly eval + PSI drift + CI gate)*
18. Why Postgres and not Mongo? *(relational integrity, JSONB + pgvector, window functions)*
19. Why Celery and not just `asyncio`? *(CPU-bound work must not block the event loop)*
20. What would you do differently if you had 3 more months? *(honest roadmap: edge inference, active learning, WhatsApp scale)*

---

## 15. Monetisation & the real-product path

| Layer | Model | Effort |
|---|---|---|
| Free | Farmer gets 5 scans/month + basic advisor | 0 |
| Pro | Unlimited scans, yield forecast, voice advisor — ₹149/month | 2 weeks |
| Marketplace | Input delivery with dealer margin (10–15 %) | 6 weeks |
| B2G | State agri dept licence — per-district annual fee | 3 months |
| B2B | FPO / insurance underwriting using the yield model | 2 months |

The strongest business insight: **the yield model is the product**. Insurers and
state procurement agencies need per-field yield estimates with calibrated
intervals — the same model that tells a farmer "expect 3.2 t/ha" tells an
insurer "this parcel's yield is in the bottom decile". One model, two paying
customers.

---

## 16. How to actually work on this

**Daily loop (3–4 h):**
1. 45 min — read one paper or one section of the master plan
2. 2 h — build (one commit-sized unit, tests with it)
3. 30 min — update the README / notes with what changed
4. 15 min — push + note the next smallest step

**Rules that will save you:**
- One phase at a time. Do not start the frontend before the disease model works.
- Every model needs a **golden set and a baseline** before you train anything.
  Otherwise you cannot prove improvement.
- Write the **eval harness before the model**. It is the thing you show.
- Commit the **results**, not just the code: `results/v2.1.0.json` with metrics.
- If a phase takes 2× longer, cut scope, not quality. A smaller finished
  system beats a bigger unfinished one.
- Ask for help on the *domain* (agronomy, Sentinel specs), never on the code.
- Re-record the demo every week — it is 20 minutes and it will save you at the end.

**Definition of done for the whole project:**
A stranger can clone the repo, run `docker compose up`, see a working dashboard,
upload a leaf photo, get a diagnosis with a saliency map, read a yield forecast
with an interval, ask a question and get a cited answer — and read the README
and understand the whole system in 10 minutes. **That** is a full-scale project.
