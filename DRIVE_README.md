# Dhenu — AI-Driven Multimodal Crop Intelligence Platform for Indian Agriculture

**This folder is the complete Dhenu project: source, trained models, real datasets, evaluation artefacts and the college report.**

The folder mirrors the repository layout, so it can be used as a browsable copy of the project, and every file is
individually readable in Drive — no need to download a single archive to review the code or the report.

---

## Start here

| If you want to… | Open |
|---|---|
| Read the college report | `docs/COLLEGE_REPORT.md` (850 lines, 13 sections) |
| Prepare for an interview | `docs/INTERVIEW_PREP.md` (26 questions with model answers) |
| Understand the system | `docs/ARCHITECTURE.md` |
| See the numbers | `results/` — six JSON artefacts, one per component |
| Read the code | `backend/app/` (FastAPI service) and `frontend/src/` (React PWA) |
| **Run it in VS Code** | **`docs/RUN_LOCALLY_VSCODE.md`** — step-by-step, Windows/macOS/Linux |

---

## Download & run it — one file

`dhenu-release.zip` in the root of this folder is the **whole project, packaged**: source, trained models, the
retrieval index, the manifests, the real corpus, the yield dataset, the evaluation artefacts, the docs and the
college report.

| | |
|---|---|
| File | `dhenu-release.zip` (root of this folder) |
| Size | ≈48 MiB compressed, ≈270 entries |
| SHA-256 | see `RELEASE_SHA256.txt` next to the archive in this folder (an archive cannot contain its own checksum) |
| Rebuild it | `bash scripts/build_release_zip.sh` |

```bash
unzip dhenu-release.zip -d dhenu && cd dhenu

# backend  (Python 3.10 – 3.13)
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # add requirements-dev.txt for the test suite
cp .env.example .env                    # SQLite + local fallbacks work out of the box
python scripts/seed.py                  # 5 users · 3 farmers · 4 fields · 6 schemes
uvicorn app.main:app --port 8000

# frontend
cd ../frontend && npm install && npm run dev        # http://localhost:5173
```

### Or with one command (no manual venv juggling)

```bash
python scripts/dev_api.py      # venv + deps + seed + API on :8000
python scripts/dev_web.py      # npm install + web app on :5173
```

Both work on Windows, macOS and Linux, and they detect a missing NVIDIA GPU and
install the CPU build of PyTorch instead of the multi-gigabyte CUDA one.
In VS Code the same commands are wired up as **Ctrl+Shift+B → "Dhenu: Run
everything"**, and `docs/RUN_LOCALLY_VSCODE.md` is the full walkthrough
(install, run, debug, test, troubleshoot).

**On a CPU-only machine** install PyTorch from the CPU wheel index first, otherwise pip pulls the multi-gigabyte
CUDA build:

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
pip install -r requirements.txt
```

Verify the download end to end:

```bash
python scripts/verify_end_to_end.py     # 54/54 checks against the running API
cd backend && python -m pytest          # 130 passed
```

### What was verified on a clean machine

The archive was extracted to an empty directory on a machine with **no** Python packages and was run from there:

| Check | Result |
|---|---|
| `pip install -r requirements.txt` into a fresh venv (CPython 3.13) | resolved to wheels only — numpy 2.3.5, torch 2.14.1+cpu, torchvision 0.29.1+cpu, rasterio 1.5.2, onnxruntime 1.31.0 |
| `python -m pytest` in that fresh venv | **130 passed**, exit code 0 |
| `python scripts/verify_end_to_end.py` against the API started from the extracted copy | **54/54 checks passed** |
| SHA-256 of the archive on Drive vs. locally built archive | identical |

### Bundled demo photographs

The 2.18 GB PlantVillage copy is not in the archive, but `data/demo_samples/` ships **12 real leaf photographs**
(190 KB) — one per demo class, each one selected by the served model's own prediction path, with provenance in
`data/demo_samples/manifest.json`. The end-to-end harness uses the full PlantVillage copy when it is present and
falls back to these samples otherwise, so the release is demonstrable straight after unzipping. Rebuild them with
`python scripts/build_demo_samples.py`.

---

## What is in here

```
Dhenu/
├── dhenu-release.zip the whole project, packaged (50.7 MB) — see "Download & run it" above
├── backend/          FastAPI service, 14 ORM entities, Alembic migration, 130 tests
│   ├── app/
│   │   ├── api/v1/   11 routers — auth, farmers, disease, yield, advisor, schemes,
│   │   │             admin, evaluations, whatsapp, files, health
│   │   ├── ml/      features · calibration · gradcam · registry · training · inference · eval
│   │   ├── models/   SQLAlchemy entities
│   │   └── services/ cache · storage · weather · whatsapp
│   ├── artifacts/
│   │   ├── training/v1.0.0/   model.pt · best.pt · model.onnx (+ .data) · history.json
│   │   ├── yield_lgbm/        v1.0.0.joblib (fitted estimator) + v1.0.0.json (sidecar)
│   │   └── registry.json      staging → canary → prod pointers + metrics
│   ├── tests/        130 tests (unit, API integration, serving-consistency, Grad-CAM regression)
│   └── alembic/      0001_initial — 14 tables
├── frontend/         React 18 + TypeScript + Vite PWA (service worker, install prompt, offline)
├── data/
│   ├── manifests/    train 35,334 · val 5,213 · calib 3,049 · golden 950 (leakage-free)
│   ├── demo_samples/ 12 real leaf photographs (190 KB) that ship with the release
│   ├── corpus/       600 real agronomy documents (1,644,396 chars)
│   ├── golden/       frozen golden query set
│   └── yield/        dataset.csv (150,942 rows) + production + districts + weather
├── artifacts/index/  retrieval index: 2,327 chunks + LSA encoder + golden queries
├── results/          disease_v1.0.0 · yield_v1.0.0 · retrieval_metrics · encoder_comparison
├── data/raw/         the official PlantVillage train/test split lists
├── scripts/          every data-preparation and verification script
├── docs/             the five project documents
├── infra/            docker-compose + nginx
└── .github/workflows/ci.yml
```

---

## Headline results (all measured, not asserted)

| Component | Result |
|---|---|
| **Leaf disease** — MobileNetV3-Small + TTA + temperature calibration + Grad-CAM + abstention | golden accuracy **0.9863**, macro-F1 **0.9862**, ECE **0.0204**, temperature 0.7231, on 950 frozen never-trained-on images |
| **Yield forecasting** — LightGBM + split conformal | on **60 unseen districts**: MAE **1.30 t/ha**, R² **0.825**, coverage **0.843** (nominal 0.85); temporal 2013–2015 hold-out R² 0.88 |
| **Crop health from space** — Sentinel-2 L2A NDVI/EVI | **11 real observations**, NDVI 0.2513–0.5474, EVI 0.5167–0.8526, Jul–Oct 2026 |
| **Agronomy advisor** — hybrid retrieval with citations | hit@1 **0.80**, hit@5 **0.925**, MRR@5 **0.847** on 40 golden farmer queries |
| **Scheme eligibility** — JSON-DSL rule engine | auditable per-scheme reasons, missing-data tolerant, no opaque model |
| **Platform** | 29 API paths / 31 operations · **130 tests passing** · **54/54 end-to-end checks** |

---

## Running it

```bash
# 1. Backend
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # add -r requirements-dev.txt to run the tests
cp .env.example .env          # SQLite + local fallbacks work out of the box
alembic upgrade head
python scripts/seed.py         # 5 users · 3 farmers · 4 fields · 6 schemes
uvicorn app.main:app --reload

# 2. Frontend
cd frontend && npm install && npm run dev
```

The production stack is `docker compose` (Postgres + pgvector, Redis, MinIO, Celery, nginx) — see `infra/`.

**Seeded credentials** — `admin@dhenu.dev` / `Admin@12345` · `officer@dhenu.dev` / `Officer@123` ·
`farmer@dhenu.dev` / `Farmer@123`.

---

## Reproducing the numbers

Every command is listed in `docs/COLLEGE_REPORT.md` → Appendix A. The scripts that build every artefact from
scratch are:

```bash
python scripts/prepare_real_data.py --root data/raw --train-per-class 600   # images + manifests + golden set
python scripts/build_corpus.py --crawl --min-chars 800                      # agronomy corpus
python scripts/build_index.py --dense-weight 0.0                             # retrieval index
python scripts/prepare_ndvi.py --lon 75.94842 --lat 12.33301                # Sentinel-2 series
python scripts/prepare_yield_data.py --out data/yield --allow-missing-weather  # ERA5 + production
python scripts/export_onnx.py --checkpoint backend/artifacts/training/v1.0.0/model.pt
python scripts/verify_end_to_end.py                                         # 54 end-to-end checks
```

---

## What is deliberately *not* in this folder, and why

| Not included | Why | How to get it |
|---|---|---|
| The raw PlantVillage images (2.18 GB) | Too large for a browsable copy; the download is a 1,333-member selective ZIP extraction | `python scripts/fetch_plantvillage_subset.py` (HTTP Range requests, resumable) |
| The raw ERA5 chunks (~1,500 × 110 KB) | The same — and the free Open-Meteo quota caps the fetch rate anyway | `python scripts/prepare_yield_data.py --out data/yield` (resumes from its chunk cache) |
| `backend/.env` | It is in `.gitignore` and holds the local secret key | `cp backend/.env.example backend/.env` |
| `node_modules/`, `dist/`, `__pycache__` | Build output and dependencies | `npm install`, `npm run build` |

The **calibration (3,049) and golden (950) image sets are fully materialised** here, so every published metric can be
recomputed from this folder without re-downloading anything.

The same exclusions apply to `dhenu-release.zip`. In place of the raw photographs it ships `data/demo_samples/` —
12 real leaf photographs selected through the served model's own prediction path — so the classifier and the
verification harness work immediately after unzipping, without a 2 GB download.

`backend/requirements.txt` uses ranges where an exact pin would break a supported Python version (the pinned
`torchvision 0.20.1` and `numpy 1.26.4` have no CPython 3.13 wheel, so a clean install failed outright).
`backend/requirements-lock.txt` records the exact versions the release was verified against.

---

## Data provenance

| Dataset | Source | Licence / note |
|---|---|---|
| PlantVillage | HuggingFace `mohanty/PlantVillage` | Research use; the official train/test split is used, verified zero-overlap |
| Sentinel-2 L2A | AWS Open Data `sentinel-s2-l2a` | Public, free |
| ERA5 climate | Open-Meteo archive API | Free, non-commercial |
| District crop production | "Crop Production in India" (Dept. of Agriculture statistics) | Public statistics |
| Agronomy corpus | TNAU Agritech Portal and companion extension sources | Crawled for research; quoted with source URLs |

---

*Dhenu — built for a college submission, a portfolio, and an interview.*
