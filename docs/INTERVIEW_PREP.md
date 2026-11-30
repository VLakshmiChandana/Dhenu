# Interview Preparation — Model Answers

> Every answer references a real file in this repo. If you cannot point at the
> code, you have not finished the project.

> **Practice interactively:** the app ships a mock-interview mode at
> **`/interview`** — 26 questions across ML fundamentals, deep learning,
> MLOps & evaluation, backend & system design, agriculture and behavioural
> rounds. Each question is graded instantly, and every explanation doubles as
> a revision sheet. The source of truth for those questions is
> `frontend/src/lib/interviewQuestions.ts`.

## The five-second version

Dhenu is a multimodal crop-intelligence platform for Indian smallholders.
It has five AI components — a calibrated leaf-disease classifier that
**abstains** instead of guessing, a LightGBM yield forecaster with
**conformal intervals**, a Sentinel-2 NDVI/EVI processor that reads JP2
scenes straight from AWS Open Data, a **grounded, citing** agronomy advisor
over a real crawled corpus, and an auditable scheme-eligibility rule engine.
It ships as a PWA and a 5-language WhatsApp/IVR bot.

The thing that makes it defensible in an interview is not any single model —
it is the **evidence discipline**: a frozen golden set that gates every model
change in CI, published ablations (including the one that made the system
*simpler*), uncertainty quantified rather than assumed, and every external
dependency given a fallback so the core survives without it.

---

### 1. Walk me through the architecture in 2 minutes.

Dhenu is a FastAPI service with four layers. The **API layer** handles auth
(JWT + role-based guards), field/soil/scheme CRUD, image inference, yield
forecasting and a grounded advisor — sync REST plus one WebSocket for token
streaming. The **ML layer** holds five models behind a versioned registry:
a calibrated MobileNetV3 disease classifier with Grad-CAM, a LightGBM yield
forecaster with conformal intervals, a Sentinel-2 NDVI processor that reads
COGs directly from AWS Open Data, a hybrid BM25+dense RAG advisor, and a
rule-plus-propensity scheme matcher. The **async layer** is Celery + Redis with
three queues — `geo` for the nightly satellite refresh, `batch` for
backfills, `notify` for escalations. The **data layer** is Postgres with
pgvector for the relational core, MinIO for images, and Redis for cache and
broker. The key design choice: the API never blocks. CPU-bound inference runs
in a threadpool, and everything long-running is a Celery task.
→ `docs/ARCHITECTURE.md`, `backend/app/main.py`

---

### 2. Why MobileNetV3 and not ResNet-50?

MobileNetV3-Small is ~2.4 M parameters versus ResNet-50's 25.6 M — 10×
smaller, and roughly 8× faster on CPU. Our deployment target is a ₹6,000
Android phone on a 3G connection, where a 1.4 MB model downloads in a second
and a 100 MB model does not. On the PlantVillage benchmark the accuracy gap is
about 1 %, which is irrelevant next to a 10× latency and size difference. I
also chose MobileNetV3 because it has a hard-swish activation and a squeeze-excite
block that quantises well — I export it to ONNX and int8-quantise it for the
edge path.
→ `backend/app/ml/inference/disease.py`

---

### 3. How do you know the model is calibrated?

Raw softmax is over-confident, especially after fine-tuning with label
smoothing. I split off a calibration set that is never used for training, fit a
single temperature parameter by minimising NLL on that set (Guo et al.,
2017), and then report **Expected Calibration Error** — the weighted gap
between confidence and accuracy across 15 bins. A model that says "0.9" should
be right 90 % of the time; ECE measures that gap directly. The temperature is
stored inside the checkpoint, so serving applies it automatically and the
abstention threshold means the same thing on every model version.
→ `backend/app/ml/calibration.py`

---

### 4. What is the abstention threshold and how did you pick 0.55?

Abstention is the single most important production decision in this project,
because a confident wrong diagnosis costs a farmer an entire season. I plot the
**risk-coverage curve**: for each threshold, what fraction of cases do we
accept, and what is the error rate on the accepted subset. The operating point
is chosen from that curve — 0.55 sits at roughly 70–75 % coverage with error
under 5 %, and the remaining 25 % is routed to a human agronomist instead of
being guessed. The threshold is a config value (`abstain_threshold`) so it can
be retuned per model version without a code change.
→ `backend/app/ml/eval/metrics.py` (`risk_coverage_curve`)

---

### 5. Why macro-F1 and not accuracy?

PlantVillage is long-tailed — "healthy" outnumbers most diseases several times
over. On an imbalanced set, a model that predicts "healthy" every time can
score 40 % accuracy and be useless, because the rare diseases are exactly the
cases that destroy a crop. Macro-F1 averages per-class F1 equally, so a rare
disease with 20 % recall tanks the score. I also publish a per-class report and
the confusion matrix, because the failure that matters is specific: which
disease gets confused with which, and at what severity.
→ `backend/app/ml/eval/metrics.py`

---

### 6. How do you prevent leakage in the yield model?

Two ways. First, **temporal split, not random**: train on years ≤ Y−2 and
test on the last two years. A random split lets the model memorise a
district-year and inflates R² — it tells you what the model remembers, not
what it will do next season. Second, **as-of feature slicing**: every feature
is built from data available strictly before the prediction date, so a
post-harvest NDVI reading can never leak into a pre-harvest forecast. I
verified the second one by re-running the pipeline with all feature timestamps
asserted to be ≤ `as_of`.
→ `backend/app/ml/training/train_yield.py`

---

### 7. What is conformal prediction, and why does a farmer need it?

A point estimate like "3.2 t/ha" is false precision — the farmer has no idea
whether that is 2.9 or 3.6. Split conformal gives a *range* with a guarantee:
I compute absolute residuals on a held-out calibration split, take the
(1−α) quantile, and report `[ŷ − q, ŷ + q]`. The guarantee is
**distribution-free** — it holds regardless of the error distribution, unlike
a parametric interval. At α = 0.15 the interval covers the true yield at least
85 % of the time, and I verify that empirically on the temporal holdout. The
same interval is what an insurer needs, which is why this model has a second
customer.
→ `backend/app/ml/inference/yield_model.py`

---

### 8. BM25 vs dense retrieval — when does each win?

BM25 wins on **exact rare terms**: "PAWC", "Kharif Z-71", "FYM 25 t/ha",
"PM-KISAN" — anything where token overlap is the signal. Dense retrieval wins
on **paraphrase**: "how do I stop my leaves drying" ↔ "managing drought stress
in sorghum". A pure dense system quietly misses exact technical strings; a pure
BM25 system cannot answer a rephrased question. That is exactly why I run both
and fuse them.
→ `backend/app/ml/inference/rag.py`

---

### 9. What is Reciprocal Rank Fusion and why not score fusion?

RRF combines the two rankings by **rank position**, not by score:
`score = Σ 1/(k + rank)`, k = 60. Score fusion would require the BM25 score
and the cosine similarity to be on a comparable scale — they are not, and
normalising them requires a tuning step that is easy to get wrong and easy to
break. RRF is training-free, parameter-light, has no scale assumption, and is
the standard fusion used in production hybrid search. I keep the raw
lexical/dense ranks for ablation, so I can measure RRF against BM25-only and
dense-only on the golden query set.
→ `backend/app/ml/inference/rag.py` (`HybridIndex.search`)

---

### 10. How do you stop the LLM hallucinating pesticide doses?

Four layers. (1) The system prompt forbids inventing scheme names, prices,
doses or brands. (2) The model only sees retrieved chunks as context and must
cite them. (3) If retrieval coverage is low, the answer is escalated to an
officer rather than generated. (4) When no LLM is configured, the pipeline
falls back to a deterministic extractive composer that can only state facts
present in the corpus — so even the degraded path cannot hallucinate. On top of
that, the domain corpus itself carries the correct doses, so a correct answer
is always available to retrieve.
→ `backend/app/ml/inference/rag.py` (`GROUNDED_SYSTEM_PROMPT`, `ExtractiveComposer`)

---

### 11. How do you read Sentinel-2 without downloading a gigabyte?

Sentinel-2 L2A on AWS Open Data is stored as **Cloud-Optimised GeoTIFFs**. I
open them with rasterio over the `/vsicurl` virtual filesystem, which issues
HTTP **range requests** for exactly the byte ranges needed. I compute the
plot's bounding box, convert it to a rasterio window, and read only B4, B8, B2
and SCL for that window — for a 1-hectare plot that is a few hundred KB
instead of the full ~1 GB scene. There is no API key and no signup; the bucket
is public.
→ `backend/app/ml/inference/ndvi.py`

---

### 12. How do you cloud-mask?

With the **SCL (Scene Classification Layer)** band at 20 m, which assigns each
pixel a class: 0 = nodata, 1 = saturated/defective, 2 = dark area, 3 = cloud
shadow, 4 = vegetation, 5 = non-vegetation, 6 = water, 7 = unclassified,
8 = cloud medium probability, 9 = cloud high probability, 10 = thin cirrus,
11 = snow. I keep a clear set and drop everything else, then record
`cloud_pct` for the scene. Keeping the percentage rather than a hard filter
means the model can learn to distrust a noisy observation instead of the
observation disappearing.
→ `backend/app/ml/inference/ndvi.py` (`SCL_CLEAR`)

---

### 13. How do you deploy a new model safely?

Artifacts go into a versioned registry with `staging` and `prod` stages held
side by side. A candidate is trained, evaluated against the golden set, and
registered as `staging`. The CI gate (`run_gate.py`) refuses the merge if
macro-F1 drops below the threshold or ECE rises above it. Promotion to `prod`
is one API call, and rollback is another — the previous version is still on
disk and gets re-promoted instantly. Weights load lazily once per process, so
promoting does not mean reloading the model on every request.
→ `backend/app/ml/registry.py`, `backend/app/ml/eval/run_gate.py`

---

### 14. How would you scale to 100,000 farmers?

The API is stateless, so it scales horizontally behind a load balancer. Reads
that dominate the dashboard go to Postgres read replicas; the hot path for the
advisor is the vector search, which moves to pgvector with an HNSW index and
later to a dedicated vector service. Inference is the real bottleneck, so I
export the classifier to ONNX, quantise to int8, and serve it from CPU
replicas, adding a GPU node only for training and for the models that need it.
Heavy work moves to Celery with SQS behind it for autoscaling. Images and
imagery go to S3 plus a CDN. And I would add a caching layer in front of
inference with a content hash — the same photo is uploaded repeatedly by
extension officers, so the hit rate is high.
→ `docs/ARCHITECTURE.md` § 11

---

### 15. What happens if the weather API is down?

The aggregator returns zeros for the window, the feature vector is still
valid, and the forecaster degrades to the weather-insensitive part of the
model. The endpoint returns a forecast with a wider interval rather than a
500, because a farmer needs *something* and the honest thing is to widen the
uncertainty. In production this would be a cached last-known-good weather
window plus a staleness flag surfaced in the response.
→ `backend/app/services/weather.py`, `backend/app/ml/features.py`

---

### 16. How do you keep farmer PII safe?

Minimise first — I never store a raw Aadhaar number, only an HMAC of it. Then
authorise every read: a field access compares `field.farmer.user_id` to the
caller, and only `agro_officer` / `admin` bypass it. Every privileged action
writes to an append-only `audit_logs` table with actor, action, entity and IP.
Erasure requests hard-delete the PII and retain only the audit trail. That
maps directly onto the DPDP Act 2023 requirements, which is also the framing
I used in the project report.
→ `backend/app/models/audit.py`, `backend/app/api/v1/farmers.py`

---

### 17. How do you know the model still works in production?

Three layers. In CI, the gate blocks any regression against the recorded
baseline. In production, a nightly Celery job re-runs the evaluation on fresh
labelled data and a **Population Stability Index** monitor watches the feature
distributions for drift — PSI above ~0.2 means the inputs have shifted and the
model should be re-validated. And every prediction stores its model version,
so I can slice production accuracy by model version and detect degradation
before users report it.
→ `backend/app/workers/tasks.py`, `backend/app/ml/eval/run_gate.py`

---

### 18. Why Postgres and not MongoDB?

The domain is relational: a field belongs to a farmer, a prediction belongs to
an image, a forecast belongs to a field-season-year, and those relationships
carry integrity constraints that prevent duplicate forecasts and orphaned rows.
Postgres also gives me `JSONB` for semi-structured payloads (top-k predictions,
feature vectors, retrieval citations) without giving up relational modelling,
and pgvector lets the RAG index live in the same database with the same
transactional guarantees — one backup, one consistency model. Window functions
and CTEs are useful for the dashboard aggregations.
→ `backend/app/models/`

---

### 19. Why Celery and not just asyncio?

Because the work is not I/O-bound in the way asyncio handles well — it is
CPU-bound and network-heavy. Satellite processing reads COGs and computes
zonal statistics over hundreds of thousands of pixels; a fine-tuned model
inference takes tens of milliseconds of pure CPU. Running that on the event
loop would block every other request. Celery gives me a separate process pool
with its own concurrency, plus retries, late acknowledgements, scheduling
(beat) and per-queue routing. Inside the request path I still use asyncio
where it is right — `asyncio.to_thread` for the synchronous inference call.
→ `backend/app/workers/celery_app.py`, `backend/app/api/v1/disease.py`

---

### 20. What would you do differently with three more months?

Three things, in priority order. First, **the active-learning loop** — the
abstained cases are already routed to agronomists for review; labelling those
and retraining is the cheapest accuracy gain available, and it uses the data
the system is already generating. Second, **edge inference** — the ONNX int8
export, so the phone does inference locally and only sends a low-confidence
image to the server, which cuts bandwidth and cost dramatically. Third, the
**WhatsApp and IVR channels**, because a farmer without a smartphone in hand
is still a farmer. I would also spend time on a proper dataset card and model
card, which I wrote but deserve more rigor.
→ `docs/MASTER_PLAN.md`

---

## Questions you should ask THEM

1. "How do you evaluate a model's quality in production — offline metrics, online metrics, or both?"
2. "When a model's confidence is low, what does the product do? Who owns the fallback?"
3. "How much of your ML is retrieval and prompting versus modelling, and how do you decide where to draw the line?"
4. "What is your stance on models making recommendations in a safety-relevant domain?"
5. "How do you handle a model that is great offline but the input distribution in production is different?"

## Stories to have ready

| Story | The point |
|---|---|
| **A real bug I found** | Debugging discipline — e.g. the class-weighting bug that made the model never predict a rare disease |
| **A wrong turn** | Random split → temporal split for the yield model; the inflated R² and why it mattered |
| **A tradeoff I made** | Latency vs accuracy: TTA on by default, off under load |
| **A user constraint** | English-first tools fail; multilingual retrieval had to work on Kannada tokens, not just translations |
| **A failure I designed for** | Abstention and escalation were designed, not bolted on |


---

## 21. Why is the hybrid retrieval *worse* than plain BM25 on your own benchmark?

Because your benchmark queries are **terminological**. A farmer types "How much
mancozeb should I mix per litre for leaf spot?" — the disease name and the
chemical name are both in the document title. BM25 with IDF weighting is close
to optimal for that query distribution, and the dense retriever can only
approximate what an exact token match gives for free.

The sweep over 20 combinations of $(w_\text{lex}, w_\text{dense})$ selected
**lexical 1.0 / dense 0.0**: every configuration with a non-zero dense weight
scored *worse* on the golden set (MRR 0.882 → 0.834) **and** worse on the
paraphrase set (0.667 → 0.417).

There is a second, deeper reason: **LSA is not a semantic encoder**. Truncated
SVD of TF-IDF is a linear topic model — its cosine similarity is still
fundamentally lexical, just smoothed over co-occurrence patterns. So it cannot
rescue the paraphrase case either; it only dilutes a stronger signal.

What I did about it:

1. **Shipped the measured optimum**, not the more complex design. The dense
   path stays in the code as a configurable, weight-controlled retriever — the
   abstraction, the encoder interface and the sweep harness are all real.
2. **Added a paraphrase evaluation set** (symptom-described, no disease term)
   so the weakness is measured rather than hidden. MRR 0.667 there.
3. **Identified the actual fix**: a pretrained multilingual encoder
   (`paraphrase-multilingual-MiniLM-L12-v2`) plus a larger corpus. The LSA
   fallback exists because the project must run in CI with no model download.

→ `scripts/compare_encoders.py`, `results/encoder_comparison.json`

**Why this is a strength, not a weakness:** an interviewer who asks "why did
you build a hybrid if the components are worse?" wants to hear that you
measured it, understood *why*, and chose accordingly — and that you know what
would change the answer.

---

## 22. What would you do differently with three more months?

**P0 — Collect field images.** PlantVillage is a lab dataset: uniform
background, controlled lighting. The 0.9809 golden macro-F1 is a *lab-image*
number and I would say so every time I quote it. A partner farm and a labelled
field-photo set is the only thing that fixes the single largest risk in the
project. No amount of modelling compensates.

**P0 — Go multilingual on the retrieval side.** The bot detects and replies in
Hindi, Kannada, Telugu and Tamil, but the corpus is English-only, so the
multilingual answers are templated rather than translated-and-grounded. The
fix is a multilingual dense encoder plus a multilingual golden query set.

**P1 — Field-level yield data.** The yield model is district-level; applying it
to one field is a scale transfer with a measurable ecological-fallacy risk. The
grouped-by-district split quantifies that risk instead of hiding it, but field
data removes it.

**P1 — Close the corpus gaps.** Rice blast, early blight and leaf scorch have
no dedicated dosage page in the corpus. The advisor correctly refuses rather
than inventing a dosage — but "correctly refuses" is still a gap the farmer
feels.

**P2 — int8 quantised ONNX for low-end Android.** Feature phones, not
flagships, are the realistic target.

→ `docs/COLLEGE_REPORT.md` §11.2

---

## 23. Your advisor gives a pesticide dosage. How do you know it is safe?

Because the advisor **cannot invent one**. The pipeline is: retrieve → compose
**only** from the retrieved passages → attach the source URL → refuse if
retrieval confidence is below threshold. 163 of the 600 documents in the corpus
contain explicit dosages, and the bot quotes them with a citation.

The same principle drives the classifier's abstention: below a calibrated
confidence of 0.55 it returns "I am not sure — a local agriculture officer will
verify this", because a confident wrong answer costs a farmer a season, while
an honest refusal costs them ten minutes.

This is the single design decision I would defend hardest in the interview,
and it is the one most projects get wrong: they optimise for "the model always
answers" when the right objective is "the model is right when it answers".

→ `backend/app/api/v1/whatsapp.py`, `backend/app/ml/inference/rag.py`

---

## 24. You have a WhatsApp bot. Why not just a web app?

Because the deployment constraint is the phone, not the browser. The target
user is on a shared Android handset with patchy connectivity and, often, low
literacy. So:

- **WhatsApp** is already installed and already used for everything else.
- **Voice (TwiML IVR)** removes the typing barrier entirely.
- The **PWA** covers the farmer who prefers a browser, and works offline.
- The **webhook → 200 → queue → worker** flow is correct because the provider
  times out and retries; doing inference inline would duplicate work and
  duplicate billing.

The bot speaks English, Hindi, Kannada, Telugu and Tamil, detects the language
from the script, and handles `help` / `stop` / `yield` / `scheme` without
touching a model at all.

→ `backend/app/services/whatsapp.py`, `backend/app/api/v1/whatsapp.py`

---

## 25. Your CI blocks merges on a golden set of 950 images. Isn't that overfitting?

It would be if the golden set were used for anything except gating. The
discipline is:

1. The golden set is **excluded from training, validation and calibration**.
2. It is **curated** (25 per class, so macro-F1 is not dominated by frequent
   classes) and **frozen in version control**.
3. It is used **only** for the gate and the final report — never for early
   stopping, never for hyper-parameter selection.
4. The split was made **at source-folder level before any selection**, so
   near-duplicate photographs of the same leaf cannot straddle two splits.

The known risk — engineers gradually tuning *against* the gate — is real. The
mitigation is that the golden set is published and frozen: if it has to
change, the metric has to be **re-baselined explicitly in a commit**, so the
history stays auditable. And for the retrieval side I publish the *entire*
weight sweep, including the losing configurations, in
`results/encoder_comparison.json`.

→ `backend/app/ml/eval/run_gate.py`, `scripts/prepare_real_data.py`

---

## 26. What is the most interesting bug you hit?

Three, and they are all the kind that produce a *plausible-looking but wrong*
result rather than a crash:

1. **The pretrained backbone was not loading.** The checkpoint loader included
   `classifier.*` keys, so `load_state_dict` raised and the exception was
   swallowed — leaving random weights and a training curve that looked
   entirely normal. The fix is to filter the head, load, and **assert that at
   least 50 tensors loaded**. A silent fallback is worse than a crash.
2. **The cross-encoder reranker downloaded 470 MB inside the request path.**
   The first farmer query would have taken minutes. It is now opt-in and loaded
   with `local_files_only=True`, so a query can never trigger a download.
3. **`init_models()` was silently failing** because it imported `app.db.models`
   when the entities live in `app.models`. The exception was swallowed by the
   lifespan handler, so the schema was never actually created — and the API
   still returned 200s. That one only surfaced because I ran the seed script
   against a clean database.

The general lesson: **swallowed exceptions are how wrong systems ship**. Every
one of these was found by making a failure loud — an assertion, a log line, a
test against a clean database.

→ `backend/app/ml/training/train_disease.py`, `backend/app/ml/inference/rag.py`,
`backend/app/db/session.py`
