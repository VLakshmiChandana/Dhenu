<div align="center">

# 🌾 Dhenu — Multimodal Crop Intelligence Platform

**Leaf disease detection · Yield forecasting · Satellite NDVI · Grounded agronomy advisor · Scheme eligibility · WhatsApp & PWA**

[![CI](https://github.com/your-handle/dhenu/actions/workflows/ci.yml/badge.svg)](https://github.com/your-handle/dhenu/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.13-3776ab?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.162-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-18-61dafb?logo=react&logoColor=white)](https://react.dev/)
[![Tests](https://img.shields.io/badge/tests-48%20passing-22c55e)](backend/tests)
[![License](https://img.shields.io/badge/license-MIT-35c27a)](LICENSE)

</div>

---

## The problem

Agricultural extension in India is a **1-officer-to-1,000-farmers** problem.
Existing phone tools fail three ways: they are English-first, they hallucinate
a confident wrong pesticide recommendation, and they ignore the field's actual
state.

Dhenu answers with five grounded signals — **a photo, the weather, the
satellite, the soil and the farmer's own plot** — and it is built on **real
data**: real leaf photographs, real Sentinel-2 scenes, real ERA5 reanalysis,
real published district yields and a real crawled agronomy corpus.

## What it does

| Capability | Implementation |
|---|---|
| 🩺 **Leaf disease diagnosis** | MobileNetV3-Small · test-time augmentation · **temperature-calibrated** confidence · Grad-CAM saliency overlay · **abstains below threshold and escalates to a human** |
| 🌾 **Yield forecasting** | LightGBM over **ERA5 climate + satellite + soil** features · **split-conformal prediction intervals** (distribution-free coverage) · **spatially grouped** validation |
| 🛰️ **Satellite vegetation index** | Sentinel-2 L2A read directly from **AWS Open Data** via JP2 range requests over `/vsicurl` · SCL cloud masking · reprojection to the field's UTM zone · nightly idempotent Celery job |
| 💬 **Grounded agronomy advisor** | BM25 + dense hybrid retrieval → **weighted Reciprocal Rank Fusion** → grounded composer with **citations** · EN/HI/KN/TE/TA · WebSocket streaming |
| 🏛️ **Scheme eligibility** | JSON rule DSL + learned uptake-propensity score · every decision returns a human-readable reason |
| 📱 **WhatsApp + voice** | Image upload → diagnosis, text → cited advice, **TwiML voice IVR** for low-literacy users · 5 languages · webhook signature validation · console fallback |
| 📲 **Installable PWA** | Web app manifest · offline service worker (cache-first shell, network-first API) · install prompt · offline banner |

> **No API keys required** for Sentinel-2, Open-Meteo, PlantVillage or the scheme
> corpus. The LLM is optional — without one the advisor falls back to a
> deterministic extractive composer that still returns cited answers.

## Results — measured, not asserted

Every number below is produced by a script in `scripts/` and stored in
`results/`. Nothing is typed by hand.

### Disease classifier — MobileNetV3-Small + TTA + temperature scaling

| Epoch | Val macro-F1 | **Golden macro-F1** | Golden acc | **Golden ECE** |
|---|---|---|---|---|
| 0 | 0.9016 | 0.9259 | 0.9263 | 0.1140 |
| 1 | 0.9489 | 0.9604 | 0.9611 | 0.0717 |
| 2 | 0.9655 | 0.9693 | 0.9695 | 0.0555 |
| 3 | 0.9720 | **0.9809** | **0.9811** | 0.0611 |

*Golden set = **950 images** (25/class) curated from the official PlantVillage
test split, frozen in version control, excluded from train/val/calibration, and
used as the CI gate.*

### Retrieval — hybrid BM25 + dense, weighted RRF

| Configuration | hit@1 | hit@5 | MRR@5 | nDCG@5 |
|---|---|---|---|---|
| **BM25 only (lexical)** — *shipped default* | **0.850** | **0.950** | **0.882** | **0.712** |
| Dense only (LSA-256) | 0.750 | 0.875 | 0.795 | 0.677 |
| Hybrid (weighted RRF) | 0.850 | 0.950 | 0.882 | 0.712 |
| Paraphrase set (no disease term in the query) | 0.667 | 0.667 | 0.667 | 0.415 |

> **A published negative result.** The weight sweep over 20 combinations of
> $(w_\text{lex}, w_\text{dense})$ selected **lexical 1.0 / dense 0.0**: every
> configuration with a non-zero dense weight scored *worse*. Farmer queries
> contain the exact disease or chemical name, so BM25 with IDF weighting is
> close to optimal for this query distribution, and LSA is a linear topic model
> rather than a semantic encoder. The dense path is kept as a configurable
> retriever — but the shipped default is the measured optimum.
> Full sweep: [`results/encoder_comparison.json`](results/encoder_comparison.json).

### Satellite — real Sentinel-2 L2A

10 real observations for the demo field (75.94842 °E, 12.33301 °N, MGRS 43/P/FP),
July–October 2026: **NDVI 0.2513 → 0.5396** (mean 0.4666), **EVI 0.5167 → 0.7169**,
cloud-masked and reprojected.

### Yield — real district statistics + ERA5

**208,552** real district-season-crop observations (1997–2015, 646 districts,
33 states), evaluated with a **grouped-by-district** split so the test set is
geography the model has never seen, plus split-conformal intervals.

### Platform

| | |
|---|---|
| Backend tests | **48 passed** |
| API surface | 24 paths / 26 operations + 1 WebSocket |
| Frontend | TypeScript clean, production bundle, 7 pages |
| Migrations | Alembic, 14 tables, revision `0001_initial` |
| CI | lint · type check · tests · **model gate** · frontend build · `bandit` + `pip-audit` |

> `run_gate.py` **fails the build** if a candidate model regresses against the
> recorded golden-set baseline. Model regressions cannot reach `main`.

## Architecture

```mermaid
graph LR
  C[React PWA] --> N[Nginx]
  N --> F[FastAPI<br/>async · JWT · RBAC]
  F --> P[(Postgres<br/>+ pgvector)]
  F --> R[(Redis)]
  F --> M[ML layer]
  F --> W[WhatsApp / TwiML IVR]
  R --> C2[Celery workers]
  C2 --> P
  C2 --> S2[Sentinel-2<br/>AWS Open Data]
  C2 --> OM[Open-Meteo<br/>ERA5]
  M --> REG[Model registry<br/>staging → prod → rollback]
```

Full detail: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) ·
Report: [`docs/COLLEGE_REPORT.md`](docs/COLLEGE_REPORT.md) ·
Blueprint: [`docs/MASTER_PLAN.md`](docs/MASTER_PLAN.md)

## Quick start

```bash
git clone https://github.com/your-handle/dhenu.git
cd dhenu
cp backend/.env.example backend/.env

# 1. infrastructure + API + worker + frontend
docker compose -f infra/docker-compose.yml up --build

# 2. schema + demo data (users, farmers, fields, schemes, real NDVI series)
cd backend && alembic upgrade head
python -m scripts.seed --reset
```

| Service | URL |
|---|---|
| API + OpenAPI docs | http://localhost:8000/docs |
| Frontend | http://localhost:5173 |
| MinIO console | http://localhost:9001 |
| Postgres | `localhost:5432` (user/pass `dhenu`/`dhenu`) |

### Run the backend locally (no Docker)

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

### Explore the UI with no backend

```bash
cd frontend && VITE_DEMO=true npm run build && npm run preview
```

Demo mode serves realistic fixtures from `src/lib/mock.ts`, so the whole
dashboard can be explored (and screenshotted for your portfolio) without a
database or an API key.

### Reproduce the real data & the models

```bash
# 1. real leaf images + leakage-free manifests + the 950-image golden set
python scripts/prepare_real_data.py --root data/raw --train-per-class 600

# 2. train the disease classifier (calibrates, exports ONNX, registers the model)
cd backend && python -m app.ml.training.train_disease \
  --manifests ../data/manifests --version v1.0.0 \
  --epochs 9 --batch-size 24 --train-cap-per-class 600 --image-size 224

# 3. real Sentinel-2 NDVI/EVI series for the demo field
python scripts/prepare_ndvi.py --lon 75.94842 --lat 12.33301

# 4. real agronomy corpus (resumable crawler over TNAU + CropLife)
python scripts/build_corpus.py --crawl --min-chars 800

# 5. retrieval index + the full weight sweep + ablations
python scripts/build_index.py
python scripts/compare_encoders.py --phase lsa
python scripts/compare_encoders.py --phase minilm
python scripts/compare_encoders.py --phase merge

# 6. real district yield dataset (ERA5 weather + published production)
python scripts/prepare_yield_data.py --out data/yield --max-districts 300

# 7. the CI gate
cd backend && python -m app.ml.eval.run_gate --min-macro-f1 0.90 --max-ece 0.10
```

## Repository layout

```
backend/
├── alembic/          migration environment + revisions (14 tables)
├── app/
│   ├── core/         config · structured logging · password hashing & JWT
│   ├── db/           async engine/session · pgvector types
│   ├── models/       14 SQLAlchemy entities
│   ├── schemas/      Pydantic v2 request/response models
│   ├── api/v1/       auth · farmers · disease · yield · advisor · schemes · admin · files · whatsapp
│   ├── services/     redis cache · Open-Meteo client · MinIO storage · WhatsApp transports
│   ├── ml/
│   │   ├── registry.py      versioned artifacts, promotion, rollback
│   │   ├── calibration.py   temperature scaling + ECE
│   │   ├── gradcam.py       saliency maps
│   │   ├── features.py      shared feature engineering
│   │   ├── inference/       disease · yield_model · ndvi · rag · schemes · embeddings
│   │   ├── training/        train_disease · train_yield
│   │   └── eval/            metrics · harness · CI gate
│   ├── workers/      Celery app + idempotent tasks
│   └── main.py       factory, middleware, lifespan
├── scripts/seed.py   idempotent seeding (schemes, users, farmers, fields, NDVI)
├── tests/            48 tests
frontend/
├── public/           manifest.webmanifest · sw.js · icons (installable PWA)
└── src/pages/        Dashboard · DiseaseScan · YieldForecast · Advisor · Schemes · Models · Interview
scripts/              data preparation · index build · evaluation
data/                 corpus · manifests · golden set · yield dataset · NDVI series
docs/                 COLLEGE_REPORT · ARCHITECTURE · EVAL_PLAN · INTERVIEW_PREP · MASTER_PLAN
results/              one JSON per experiment (metrics + ablations)
```

## Testing

```bash
cd backend && pytest tests -v     # 48 tests
```

Coverage includes: password/JWT round-trips, temperature-scaling gradients and
ECE, BM25 ranking, hybrid retrieval relevance, RAG grounding and escalation,
conformal interval properties, risk-coverage monotonicity, scheme rule
semantics, feature engineering, WhatsApp language detection and reply
coverage, the OpenAPI route smoke test, and a full API integration test.

## Why this is built this way

Six decisions that a reviewer will notice:

1. **Abstention over guessing.** Below a calibrated confidence threshold the
   model refuses and a human takes over. A confident wrong answer costs a
   farmer a season.
2. **A frozen golden set, not a validation set.** The gate set is excluded
   from training, validation *and* calibration, and is never used for
   hyper-parameter selection — so the number means the same thing on every
   commit.
3. **Grouped splits, not random ones.** A random row split in the yield model
   leaks: neighbouring districts share weather and soil. We hold out whole
   districts, so the score measures generalisation to unseen geography.
4. **Conformal intervals.** A farmer needs a range, not a false-precision
   point estimate. Split-conformal gives a distribution-free coverage
   guarantee.
5. **Published negative results.** When the dense retriever made retrieval
   *worse*, the report says so and the simpler system ships.
6. **Graceful degradation.** Redis, MinIO and the LLM are all optional at
   runtime; the classifier, the yield model and the rule engine keep working,
   and every fallback path has a test.

## Documentation

| Document | Contents |
|---|---|
| [`docs/COLLEGE_REPORT.md`](docs/COLLEGE_REPORT.md) | **Full project report** — abstract, literature survey, methodology, results, ablations, limitations, threats to validity, references |
| [`docs/MASTER_PLAN.md`](docs/MASTER_PLAN.md) | Blueprint — ideas compared, architecture, milestones, portfolio plan |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Component diagrams, data flows, schema, scaling |
| [`docs/INTERVIEW_PREP.md`](docs/INTERVIEW_PREP.md) | Model answers for the interview questions |
| [`docs/EVAL_PLAN.md`](docs/EVAL_PLAN.md) | Evaluation strategy and metrics explained |

There is also an **interactive mock interview** in the app at `/interview` —
26 questions across ML fundamentals, deep learning, MLOps, system design,
agriculture and behavioural rounds, with instant grading, explanations and the
follow-up an interviewer would push with.

## Acknowledgements

Data from AWS Open Data (Sentinel-2 L2A), Open-Meteo (ERA5), PlantVillage
(HuggingFace), the Department of Agriculture's district crop-production
statistics, TNAU Agritech, CropLife Foundation and public government scheme
documents. Built for Indian smallholder agriculture.

## License

MIT — see [LICENSE](LICENSE).
