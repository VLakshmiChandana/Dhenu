# Running Dhenu locally in VS Code

Complete, copy-paste instructions for Windows, macOS and Linux.
Everything below has been executed end to end on a clean machine — the
commands in this guide are the ones the project was verified with.

---

## 0. What you need first

| Tool | Version | Why | Link |
|---|---|---|---|
| Python | **3.10 – 3.13** | the backend | https://www.python.org/downloads/ (Windows: tick *Add Python to PATH*) |
| Node.js | **18 or 20 LTS** | the web app | https://nodejs.org/ |
| VS Code | any current | the editor | https://code.visualstudio.com/ |
| Git | any | optional, only for `git clone` | https://git-scm.com/ |

> **Check your Python version:** open a terminal and run `python --version`.
> If it says 3.9 or older, install 3.12 from python.org and put it first on PATH.
> If `python` is not found but `py` works (Windows), use `py` everywhere below.

---

## 1. Get the code

**Option A — from Google Drive (recommended)**

1. Open the **Dhenu** folder on Drive:
   <https://drive.google.com/drive/folders/1x1nC0ZVg4PeUV4Is0DyEej1lSbi4GkJp>
2. Download **`dhenu-release.zip`** from the root of that folder.
3. Unzip it somewhere with a short path — `C:\dev\dhenu` on Windows,
   `~/dev/dhenu` on macOS/Linux. (Avoid spaces and OneDrive "Desktop" sync folders.)
4. In VS Code: **File → Open Folder…** → pick the `dhenu` folder that contains
   `README.md`, `backend/`, `frontend/`.

**Option B — from Git**

```bash
git clone <your-repo-url> dhenu
cd dhenu
```

After opening the folder, VS Code will show a *"Do you trust the authors"* prompt —
choose **Yes, I trust the authors**. Then install the recommended extensions
(click the Extensions icon → any warning → **Install All**):

* Python · Pylance · Ruff (and ESLint/Prettier for the frontend).

---

## 2. Set up the backend — one command

Open **Terminal → New Terminal** (`Ctrl+\`` / `` Ctrl+` ``) in VS Code and run:

```bash
python scripts/dev_api.py --setup-only
```

That single command:

1. creates `backend/.venv` (a virtual environment — nothing touches your system Python);
2. installs the dependencies from `backend/requirements.txt` + `backend/requirements-dev.txt`;
3. installs **PyTorch from the CPU wheel index** automatically if you have no NVIDIA GPU
   (the default PyPI wheel is ~3 GB of CUDA libraries that a laptop cannot use);
4. copies `backend/.env.example` → `backend/.env` (SQLite + local fallbacks);
5. seeds the database — 5 users, 3 farmers, 4 fields, 6 government schemes.

Expected output ends with `seed complete`. First run takes **2–5 minutes**
(mostly the PyTorch download); every later run takes about 3 seconds.

> **Manual route, if you prefer to see every step**
> ```bash
> cd backend
> python -m venv .venv
> # Windows:      .venv\Scripts\activate
> # macOS/Linux:  source .venv/bin/activate
> pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
> pip install -r requirements.txt -r requirements-dev.txt
> cp .env.example .env          # Windows: copy .env.example .env
> python scripts/seed.py
> ```

---

## 3. Run it

Two terminals, or two VS Code tasks. **The API must come up before the web app.**

### Using the VS Code tasks (F1 → *Tasks: Run Task*)

| Task | What it does |
|---|---|
| `Dhenu: 1 - Setup backend (venv + deps + seed)` | step 2 above |
| `Dhenu: 2 - Run API (:8000)` | FastAPI with hot reload on **http://localhost:8000** |
| `Dhenu: 3 - Run web app (:5173)` | Vite dev server on **http://localhost:5173** |
| `Dhenu: 4 - Run backend tests (pytest)` | 130 tests |
| `Dhenu: 5 - Run end-to-end verification` | 54 checks against both servers |
| `Dhenu: Run everything (API + web app)` | starts tasks 2 and 3 in parallel |

Press `Ctrl+Shift+B` to launch **"Dhenu: Run everything (API + web app)"** — the
default build task.

### Or with plain commands (two terminals)

```bash
# Terminal 1 — backend
python scripts/dev_api.py --serve-only      # http://localhost:8000
```

```bash
# Terminal 2 — frontend
python scripts/dev_web.py                   # http://localhost:5173
```

### Check it is alive

```bash
curl http://localhost:8000/health            # {"status":"ok","version":"1.0.0",...}
```

Then open **http://localhost:5173** in your browser.

---

## 4. Log in

| Role | Email | Password | What to look at |
|---|---|---|---|
| Farmer | `farmer@dhenu.dev` | `Farmer@123` | disease scan, yield forecast, advisor, schemes |
| Officer | `officer@dhenu.dev` | `Officer@123` | platform dashboard, escalation queue, read-only model registry |
| Admin | `admin@dhenu.dev` | `Admin@12345` | everything above + model promotion and rollback, audit trail, evaluation results |

> No account? The **Login** page lists the seeded credentials, and you can re-seed
> at any time with `python scripts/dev_api.py --setup-only --reset`.

**The interface knows who you are.** The sidebar always shows your name, your
email and your role, and the dashboard changes with it: a **farmer** sees the
fields, the Sentinel-2 vegetation index and their own scans; an **officer or
administrator** sees the platform instead - farmers served, fields monitored,
scans, and the advisor questions that were escalated and are waiting for a
human answer. Use the **Sign out** button at the bottom of the sidebar to
switch role.

### A 60-second tour of the real features

1. **Dashboard** — live metrics: models promoted, NDVI series, retrieval quality.
2. **Disease Scan →** upload `data/demo_samples/Potato___Early_blight/Potato___Early_blight_demo.jpg`
   → you get the disease name, a confidence %, a **severity tier** (moderate/high/critical),
   agronomic advice, and a **Grad-CAM heatmap** showing *where* the model looked.
3. **Yield Forecast** → pick a field → predicted t/ha with a **90 % conformal interval**.
4. **Advisor** → ask *"how much urea for ragi?"* → a cited answer with source URLs.
5. **Schemes** → your farmer profile against the real government scheme rules.
6. **Models** → the promoted models, their metrics and the audit trail.
7. **Interview** → 26 interview questions with model answers (your revision weapon).

---

## 5. Run the tests

```bash
python scripts/dev_api.py --test        # 130 tests
```

Expected: `130 passed`. Inside VS Code you also get the Testing Explorer
(the flask icon in the sidebar) — click *Run All Tests*.

With the API and the web app running, verify the whole system:

```bash
python scripts/dev_api.py --verify      # 41 checks
```

Expected: `RESULT: 41/41 checks passed`. It exercises auth and role guards, real
disease inference on real leaves, Grad-CAM byte serving, the NDVI series, the yield
forecast with its interval, the grounded advisor, scheme matching, the WhatsApp
layer in five languages, the evaluation artefacts, the model registry and the
frontend proxy.

---

### Verifying the whole platform

```bash
python scripts/dev_api.py --verify         # 54 end-to-end checks
```

`--verify` is self-contained: if the API or the web app is not running it
starts them, waits until they answer, runs the 54 checks and then stops
whatever it started. You do not need a second terminal open on the servers,
and a second run right after the first one works as well.

### Running the tests from the repository root

`pytest` also works from the top of the project (a `pytest.ini` at the root
points the suite at `backend/tests` and switches on asyncio auto-mode, so the
result is identical either way):

```bash
pytest                    # 130 passed
```

## 6. Debugging in VS Code

Press `F5` — the dropdown offers:

| Configuration | Use |
|---|---|
| **Dhenu: API (FastAPI + reload)** | break inside any API route; `Ctrl+Shift+F5` restarts |
| **Dhenu: API (no reload)** | same, without the reloader (cleaner stack traces) |
| **Dhenu: pytest (backend/tests)** | run the test suite under the debugger |
| **Dhenu: web app (Chrome)** | debug the React app (breakpoints in `frontend/src`) |
| **Dhenu: API + web app** | both at once |

Set a breakpoint by clicking the gutter next to a line in
`backend/app/api/v1/disease.py`, then hit the endpoint from the browser.

Select the interpreter with `Ctrl+Shift+P` → *Python: Select Interpreter* →
`backend/.venv/bin/python` (`backend\.venv\Scripts\python.exe` on Windows).

---

## 7. If something goes wrong

| Symptom | Cause | Fix |
|---|---|---|
| `pip install` fails with *No matching distribution found* for torch/torchvision | your Python is too old/new | use Python 3.10–3.13 |
| pip runs for 20 minutes then says *No space left on device* | it is building numpy/torch from source | your Python is 3.13 **and** the pins are old → update `backend/requirements.txt`; also set `TMPDIR` to a big disk |
| `ModuleNotFoundError: aiosqlite` | deps not installed | `python scripts/dev_api.py --setup-only` |
| `Connection refused` on :8000 | the API is not running | run task **Dhenu: 2 - Run API** |
| The web app loads but every panel is empty | the API is not running yet | the proxy forwards `/api` to :8000 |
| Login says *invalid credentials* | the DB was not seeded | `python scripts/dev_api.py --setup-only --reset` |
| `npm: command not found` | Node.js missing | install Node 18+ and restart VS Code |
| Port 5173 / 8000 already in use | something else is bound | change the port in `frontend/vite.config.ts` and in the `--port` flag |
| The model downloads ~3 GB | the CUDA wheel was installed | delete `backend/.venv`, re-run setup — it auto-detects a missing NVIDIA GPU |

---

## 8. Where things live

```
dhenu/
├── backend/
│   ├── app/
│   │   ├── api/v1/        the REST routers (disease, yield, advisor, schemes, whatsapp …)
│   │   ├── ml/            inference (disease, yield, ndvi, rag, schemes), training, eval
│   │   ├── models/        SQLAlchemy entities
│   │   └── services/      cache, storage, weather, whatsapp
│   ├── artifacts/         the trained models (model.pt, model.onnx, yield_lgbm) + registry.json
│   ├── tests/             130 tests
│   ├── scripts/seed.py    the demo data
│   └── .env               your local settings (created by the setup step)
├── frontend/src/
│   ├── pages/             Dashboard, DiseaseScan, YieldForecast, Advisor, Schemes, Models, Interview
│   ├── components/        Nav, NdviChart, FieldMap, EvalResults …
│   └── lib/               api client, types, interview question bank
├── data/
│   ├── demo_samples/      12 real leaf photographs to try the classifier with
│   ├── manifests/         the train/val/calib/golden splits
│   ├── corpus/            600 real agronomy documents behind the advisor
│   └── yield/             the real district production dataset
├── results/               the published metrics (JSON)
├── docs/                  COLLEGE_REPORT.md, INTERVIEW_PREP.md, ARCHITECTURE.md, EVAL_PLAN.md
└── scripts/               data preparation, verification and the dev helpers
```

---

## 9. Stopping, resetting, going back to zero

```bash
# stop the servers: click the trash icon on the task terminal, or Ctrl+C
# wipe the database and re-seed
python scripts/dev_api.py --setup-only --reset
# delete everything (venv + node_modules + database)
rm -rf backend/.venv frontend/node_modules backend/dhenu_dev.db      # macOS/Linux
# Windows PowerShell:
# Remove-Item -Recurse -Force backend\.venv, frontend\node_modules, backend\dhenu_dev.db
```

---

## 10. Optional: the full production stack

`infra/docker-compose.yml` brings up Postgres + pgvector, Redis, MinIO, Celery
and Nginx:

```bash
docker compose -f infra/docker-compose.yml up -d
```

Then point `backend/.env` at the Postgres DSN
(`postgresql+asyncpg://dhenu:dhenu@localhost:5432/dhenu`), run
`alembic upgrade head` inside `backend/`, and start the API and the web app
exactly as above. The app is unchanged — only the DSN and the URLs differ.

---

*Dhenu — built for a college submission, a portfolio, and an interview.*
