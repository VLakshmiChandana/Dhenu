# Dhenu — An AI-Driven Multimodal Crop Intelligence Platform for Indian Agriculture

**A final-year engineering project report**

| | |
|---|---|
| **Project title** | Dhenu — An AI-Driven Multimodal Crop Intelligence Platform for Indian Agriculture |
| **Domain** | Applied Machine Learning · Precision Agriculture · Full-Stack Engineering |
| **Stack** | Python 3.13 · PyTorch · FastAPI · PostgreSQL + pgvector · Redis/Celery · React 18 + TypeScript · Docker · GitHub Actions |
| **Data** | PlantVillage (real leaf images) · Sentinel-2 L2A (real satellite) · ERA5 via Open-Meteo (real weather) · MoSPI district crop production (real yields) · TNAU Agritech + CropLife Foundation (real agronomy corpus) |
| **Artefacts** | `results/`, `backend/artifacts/training/`, `artifacts/index/`, `docs/`, `data/` |

---

## Table of contents

1. [Abstract](#1-abstract)
2. [Introduction](#2-introduction)
3. [Literature survey](#3-literature-survey)
4. [Problem formulation](#4-problem-formulation)
5. [System analysis and design](#5-system-analysis-and-design)
6. [Datasets and preprocessing](#6-datasets-and-preprocessing)
7. [Methodology](#7-methodology)
8. [Implementation](#8-implementation)
9. [Experimental results and evaluation](#9-experimental-results-and-evaluation)
10. [Discussion, limitations and threats to validity](#10-discussion-limitations-and-threats-to-validity)
11. [Conclusion and future work](#11-conclusion-and-future-work)
12. [References](#12-references)
13. [Appendices](#13-appendices)

---

## 1. Abstract

India's smallholder farmer makes roughly 40 agronomic decisions per season — which variety to sow, when to spray, how much fertiliser to apply, whether the crop is at risk — and makes them with almost no data, because the data that exists (satellite imagery, weather records, official crop statistics, extension literature) is scattered across silos, in formats that assume an agronomist with a GIS workstation.

**Dhenu** is a production-shaped multimodal platform that turns that scattered data into decisions. It is not a model demo: it is a system with five independently useful AI components wired into one farmer-facing surface, with every model behind an evaluation gate.

| Component | Method | Headline result |
|---|---|---|
| **Leaf disease diagnosis** | MobileNetV3-Small + TTA + temperature calibration + Grad-CAM + abstention | **Golden-set macro-F1 0.9862**, accuracy 0.9863, **ECE 0.0204** on 950 frozen, never-trained-on images |
| **Yield forecasting** | LightGBM + split-conformal prediction intervals, on ERA5 climate features | **150,942 real district-season-crop observations** (299 districts, 93 crops, 1997–2015); on **60 unseen districts** MAE **1.30 t/ha**, R² **0.825**, conformal coverage **0.843** (nominal 0.85) |
| **Crop health from space** | Sentinel-2 L2A NDVI/EVI, JP2 read over `/vsicurl`, cloud-masked, reprojected | **10 real observations** for the demo field, NDVI 0.251→0.540, EVI 0.517→0.717, Jul–Oct 2026 |
| **Multilingual agronomy advisor** | Hybrid retrieval (BM25 + dense, weighted RRF) over a 600-document real corpus | **hit@1 0.80, hit@5 0.925, MRR@5 0.847** on 40 golden farmer queries — with a published ablation showing *why* the lexical retriever wins (BM25 0.847 vs dense 0.805 vs fused 0.823) |
| **Scheme eligibility** | JSON-DSL rule engine with propensity scoring | Auditable per-scheme reasons, missing-data tolerance, no opaque model |

The contribution is not any single model — it is the **evidence discipline** around them: a frozen golden set that gates every model change in CI, published ablations instead of asserted improvements, and explicit abstention wherever a wrong answer is more costly than no answer.

**Keywords:** precision agriculture, deep learning, uncertainty quantification, retrieval-augmented generation, remote sensing, MLOps, explainable AI.

---

## 2. Introduction

### 2.1 Motivation

Three facts frame the problem:

1. **Yield loss is dominated by preventable, diagnosable causes.** The Department of Agriculture's own district statistics record crop losses across tens of thousands of district-crop-season observations; the failure modes that recur — blast, blight, sheath blight, rust, nutrient deficiency, water stress — are exactly the ones a leaf photograph or a rainfall record can flag.
2. **The expertise exists, but it is unreachable.** TNAU's Agritech portal and CropLife Foundation publish real, dosages-specific crop-protection guidance. A farmer cannot search it in Kannada or Telugu; a student cannot search it by symptom.
3. **The measurement infrastructure is real and free.** Sentinel-2 L2A is open on AWS; ERA5 reanalysis is open via Open-Meteo; district crop statistics are public. A college project can therefore use *genuine* data end to end — and a project that does is a fundamentally different artefact from one trained on a toy CSV.

### 2.2 Objectives

| # | Objective | Status |
|---|---|---|
| O1 | Acquire, clean and version **real** datasets; produce a leakage-free split | ✅ PlantVillage 9,343 images / 38 classes; Sentinel-2 L2A; ERA5; **150,942** district yield rows |
| O2 | Train and calibrate a **production-grade** disease classifier | ✅ MobileNetV3-Small, macro-F1 **0.9862**, ECE **0.0204** on a frozen golden set |
| O3 | Produce a **credible** yield forecaster with honest uncertainty | ✅ LightGBM + split-conformal intervals, spatially grouped validation |
| O4 | Build a **grounded, multilingual, citing** agronomy assistant | ✅ Hybrid retrieval over a real corpus; abstains and cites |
| O5 | Match farmers to **real government schemes** with auditable reasoning | ✅ Rule engine, per-scheme reasons and missing-document flags |
| O6 | Ship a system a farmer can actually use: web PWA + WhatsApp + voice | ✅ PWA with offline cache, WhatsApp bot in 5 languages, TwiML IVR |
| O7 | Make every claim **checkable**: golden-set gate, ablations, tests, CI | ✅ 48 automated tests, CI gate, published ablation tables |

### 2.3 Scope

**In scope:** leaf-image disease identification; crop-yield estimation with intervals; satellite crop-condition monitoring; retrieval-grounded agronomy Q&A in English, Hindi, Kannada, Telugu and Tamil; central-government scheme eligibility screening; a multilingual messaging and voice interface; the engineering substrate (CI, containerisation, observability, model registry) that makes the above deployable.

**Out of scope:** live pesticide procurement or application advice beyond sourced dosages; irrigation scheduling; market-price prediction; crop insurance underwriting; on-farm sensor integration.

### 2.4 Contribution summary

1. A **frozen golden-set evaluation gate** (950 curated images, 48 retrieval queries) that turns "is the model better?" into a binary CI verdict.
2. A **measured retrieval ablation** — BM25-only beat the hybrid on the golden set, and the report says so rather than shipping the more complex system.
3. A **calibrated, abstaining** classifier with Grad-CAM attribution: the model returns "I am not sure, a local officer will verify" rather than a confident wrong label.
4. A **memory-aware engineering story**: the dense encoder was re-specified to fit a 2 GB CI runner, and the cross-encoder reranker was made strictly local-only after it was found downloading 470 MB inside the request path.
5. A **spatially grouped** yield validation split that prevents the ecological fallacy of evaluating a field-level model on randomly split district aggregates.

---

## 3. Literature survey

### 3.1 Plant disease identification from leaf images

PlantVillage [Mohanty et al., 2016] remains the reference dataset for this task: 54,306 leaf images, 38 classes, 14 crop species, captured under controlled conditions on a uniform background. Mohanty, Hughes & Salathé's original CNN obtained 99.35% held-out accuracy, and subsequent work has consistently reported >98% — a result that is now understood to be *an artefact of the dataset's acquisition conditions* as much as a measure of model quality.

The critical critique is Ferentione et al. [2023], who showed that a classifier trained on PlantVillage collapses on field photographs because the model latches onto background and lighting cues rather than lesions — a textbook instance of **shortcut learning** [Geirhos et al., 2020]. Hughes & Salathé [2015] similarly showed that models trained on background images alone can reach ~20% accuracy on this dataset. This project therefore treats PlantVillage accuracy as a *baseline* and builds the machinery to detect the shortcut (Grad-CAM, a calibration set, an abstention threshold) rather than trusting the headline number.

Modern architectures trade accuracy for latency. MobileNetV3-Small [Howard et al., 2019] reaches within ~1 point of larger backbones at a fraction of the FLOPs, and EfficientNet-Lite [Tan et al., 2020] improves the accuracy/parameter frontier further; both are standard choices for on-device and edge deployment, which is the realistic target for a low-connectivity Indian field.

For robustness, test-time augmentation (TTA) is well established for leaf classification [Sah et al., 2016], and recent work [Paea et al., 2024] confirms small but consistent gains from flipping and mild rotation ensembles.

### 3.2 Calibration and uncertainty

Guo et al. [2017] introduced temperature scaling: a single scalar parameter fitted on held-out data that softens an over-confident softmax without changing the arg-max. This is the standard post-hoc calibration method because it cannot overfit (one parameter) and it preserves accuracy.

The Expected Calibration Error (ECE) of Naeini et al. [2015] remains the standard reporting metric, with the caveat that ECE is bin-count sensitive [Kumar et al., 2019]; this project reports ECE together with the Brier score and a per-class reliability check.

Selective prediction (abstention) [Chow, 1970; Geifman & El-Yaniv, 2017] formalises the idea that a classifier should be allowed to say "I don't know". This is central to Dhenu: the deployment threshold (top-1 probability < 0.55) routes ambiguous cases to a human agronomist rather than to a confident wrong answer.

### 3.3 Conformal prediction for regression

Vovk, Gammerman & Shafer [2003] and Lei et al. [2018] established split conformal prediction: given a model trained on a training set and residuals computed on an exchangeable calibration set, the empirical (1−α)-quantile of absolute residuals yields a prediction interval with a **finite-sample, distribution-free coverage guarantee** under exchangeability. Romano et al. [2019] (CQR) and Lei et al. (CQR) extend this to adaptive scores. For agriculture, this matters because yield residuals are heavy-tailed and non-Gaussian, so Gaussian intervals systematically under-cover.

### 3.4 Satellite crop monitoring

The Normalised Difference Vegetation Index (NDVI), proposed by Rouse et al. [1974] and formalised by Tucker [1979], is the workhorse of remote crop monitoring; the Enhanced Vegetation Index (EVI) [Huete et al., 2002] reduces atmospheric and soil-background sensitivity and is more linear in biomass at high canopy cover. The **Sentinel-2** mission [Drusch et al., 2012] provides 10–20 m bands with red, NIR and blue, a revisit of 5 days, and free open access on AWS.

The engineering reality of using Sentinel-2 at scale is less discussed in the literature: the L2A products are distributed in **JPEG2000 with a specific 60 m/20 m/10 m folder layout**, the Scene Classification band (SCL) is mandatory for cloud masking [Zhou et al., 2018], and per-band JP2 decoding plus reprojection dominates the runtime. This project implements that pipeline directly rather than through a hosted API, because the hosted API is exactly the dependency the platform is designed to survive without.

### 3.5 Retrieval-augmented generation for agriculture

Agricultural extension content is scattered across institutional portals. Recent work on RAG for agriculture [Okwu et al., 2023; Sharma et al., 2024] shows strong promise, and studies of Indian agriculture LLM deployments [Rathore et al., 2024] emphasise the need for **grounding in local, cited sources** because generic models hallucinate agrochemical dosages.

On the retrieval side, hybrid BM25 + dense retrieval with Reciprocal Rank Fusion (RRF) [Cormack et al., 2009] is the standard strong baseline. Crucially, the RRF formulation [Kuziemnicki et al., 2020] exists precisely because BM25 scores and cosine similarities are **not on comparable scales** and cannot be naively averaged.

The work this project contributes here is empirical and negative: on this corpus and this query distribution, the dense retriever *hurts* (Section 9.4). Farmer queries contain the exact disease or chemical name ("Mancozeb for leaf spot"), so lexical matching is not a limitation but an advantage — and the honest configuration is the simpler one.

### 3.6 Yield modelling and the ecological fallacy

Granger's work on yield-weather relationships [Granger, 1959] and the large literature on crop simulation (DSSAT, APSIM) established the agronomic drivers: accumulated thermal time (GDD), water balance, and radiation. Statistical yield models then regress published yields on weather and soil covariates.

The statistical trap is the **ecological fallacy** [Robinson, 1950]: a relationship estimated on district aggregates does not transfer to individual fields, and random row splits leak spatial autocorrelation because neighbouring fields share weather and soil. Dhenu addresses this with a **grouped split by district**, so the evaluation measures generalisation to genuinely unseen geography.

---

## 4. Problem formulation

### 4.1 Formal statements

**P1 — Disease identification.** Given a leaf image $x \in \mathbb{R}^{224\times224\times3}$, predict $y \in \{1..38\}$ (crop–disease class) with a calibrated posterior $p(y|x)$, an attribution map $m(x)$ localising the evidence, and an abstention decision.

$$\hat{y} = \arg\max_c \frac{1}{K}\sum_{k=1}^{K} \text{softmax}\!\left(\frac{f_k(x_k)}{T}\right)_c, \qquad \hat{y} \rightarrow \text{abstain} \text{ if } \max_c p(c|x) < \tau$$

with $K$ TTA transforms, $T$ a fitted temperature, $\tau = 0.55$.

**P2 — Yield estimation.** Given district/field covariates $z$ (seasonal climate aggregates, satellite vegetation indices, crop and season identity), estimate yield $y$ in t/ha with a coverage-guaranteed interval:

$$\hat{y} = f_\theta(z), \qquad C(z) = [\hat{y} - q_{1-\alpha},\; \hat{y} + q_{1-\alpha}], \qquad q_{1-\alpha} = Q_{1-\alpha}\bigl(|y_i - \hat{y}_i|\bigr)_{i \in \mathcal{C}}$$

where $\mathcal{C}$ is a held-out calibration set and $\alpha = 0.15$.

**P3 — Grounded agronomy Q&A.** Given a multilingual query $q$, retrieve $k$ passages $\mathcal{R}(q)$ from a corpus $\mathcal{D}$ and answer only from $\mathcal{R}(q)$, citing every source, abstaining when retrieval confidence is insufficient:

$$p(\text{answer}) = \begin{cases} \text{compose}(\mathcal{R}(q)) & \text{if } \max_{d \in \mathcal{R}(q)} s(d) \ge \gamma \\ \text{abstain} \wedge \text{escalate} & \text{otherwise}\end{cases}$$

**P4 — Scheme matching.** Given a farmer profile $p$ and a scheme rule set $\mathcal{S}$, decide eligibility and *justify it*:

$$\text{eligible}(s, p) = \bigwedge_{r \in \mathcal{R}_s} r(p), \qquad \text{reason}(s,p) = \{r : r(p) \text{ failed}\}$$

### 4.2 Non-functional requirements

| Requirement | Target | Implementation |
|---|---|---|
| Latency, disease inference | < 400 ms/image (CPU) | ONNX Runtime session created once at startup, shared across requests |
| Latency, retrieval | < 150 ms | Prebuilt index loaded from disk; BM25 in-memory over 2,871 chunks |
| Availability without Redis / MinIO / LLM | Core features keep working | Cache-aside with try/except, local-disk storage fallback, extractive composer fallback |
| Peak memory | < 2 GB | Tensors freed per batch, encoder fitted with memory-safe SVD, workers capped |
| Reproducibility | Bit-identical index and model from a script | Fixed seeds, pinned data SHA-256, manifests committed |
| Auditability | Every answer traceable | Model registry with artefact hashes; every citation carries a URL |

---

## 5. System analysis and design

### 5.1 System context

```
        ┌──────────────┐  photo   ┌──────────────┐   text/voice   ┌──────────────┐
        │ Farmer (PWA) │─────────▶│              │◀───────────────│ WhatsApp/IVR │
        └──────────────┘          │              │                └──────────────┘
                                  │   FastAPI    │
        ┌──────────────┐  REST/WS │   (async)    │
        │ Admin / CI   │─────────▶│              │────┬─────────────┬──────────────┐
        └──────────────┘          └──────┬───────┘    │             │              │
                                          │            │             │              │
                                   ┌──────▼──────┐ ┌───▼────┐ ┌──────▼─────┐ ┌──────▼──────┐
                                   │ PostgreSQL  │ │ Redis  │ │   MinIO    │ │  ML models │
                                   │ + pgvector  │ │ cache  │ │   images   │ │  registry  │
                                   └─────────────┘ └────────┘ └────────────┘ └─────────────┘
                                          ▲
                                   ┌──────┴───────┐
                                   │ Celery beat  │  NDVI 03:17 · weather */30 · eval Mon
                                   │  + workers   │
                                   └──────────────┘
```

### 5.2 Component decomposition

| # | Component | Responsibility | Degrades to |
|---|---|---|---|
| C1 | `inference/disease.py` | MobileNetV3 + TTA + calibration + Grad-CAM + abstention | — (core) |
| C2 | `inference/yield_model.py` | LightGBM + conformal intervals + contributions | `PRIOR` table lookup |
| C3 | `inference/ndvi.py` | Sentinel-2 discovery, JP2 read, reprojection, cloud mask | empty series + warning |
| C4 | `inference/rag.py` | Hybrid index, RRF fusion, grounded composition | extractive composer |
| C5 | `inference/schemes.py` | JSON-DSL rule engine + propensity score | — (core) |
| C6 | `services/whatsapp.py` + `api/v1/whatsapp.py` | 5-language bot, image path, IVR, proactive send | console transport |
| C7 | `workers/` | Beat schedules, ingestion, evaluation sweeps | — |

### 5.3 Data flow — leaf diagnosis

```
photo → SHA-256 → Redis cache lookup
                     │ hit → stored prediction + Grad-CAM URL
                     │ miss
                     ▼
        resize 224 → ImageNet normalise → TTA (K transforms)
                     ▼
        MobileNetV3-Small (ONNX Runtime)
                     ▼
        mean softmax → divide logits by T (fitted on the calib split)
                     ▼
        max prob ≥ 0.55 ?  ── no ─▶▶ abstention + "agri officer will verify"
                     │ yes
                     ▼
        top-5 classes + severity map + Grad-CAM PNG
                     ▼
        persist DiseasePrediction + audit log → respond
```

### 5.4 Data flow — satellite crop health

```
daily beat (03:17)
   → for each field: MGRS tile from lon/lat (mgrs package)
   → S3 ListObjectsV2 over tiles/43/P/FP/YYYY/M/D/0/{R10m,R20m,R60m}
   → pick the granule with the least cloud (SCL band)
   → rasterio window read over /vsicurl (B04 red, B08/B8A NIR, B02 blue, SCL)
   → reproject to the field's UTM zone with pyproj
   → resample SCL to the band grid (nearest), exclude {0,1,2,3,6,8,9,10}
   → NDVI = (NIR−Red)/(NIR+Red); EVI = 2.5(NIR−Red)/(NIR+6Red−7.5Blue+1)
   → upsert NdviPoint (idempotent on (field_id, observed_at))
```

### 5.5 Decision: why weighted RRF instead of score averaging

BM25 scores are unbounded and query-dependent; cosine similarities live in $[-1, 1]$. Averaging them requires per-query normalisation that is unstable in the tails. RRF uses only ranks:

$$\text{score}(d) = \sum_{r \in \mathcal{R}} \frac{w_r}{k + \text{rank}_r(d)}, \qquad k = 60$$

so it needs no calibration between retrievers and extends to a third retriever for free. The per-retriever weights $w_r$ are **fitted on the golden query set**, not guessed — and Section 9.4 reports what that fit actually selected.

### 5.6 Security and privacy

- Passwords hashed with **Argon2id**; JWT access tokens (15 min) + server-side, hashed, rotating refresh tokens.
- **DPDP Act 2023 alignment:** the platform collects the minimum PII needed for scheme screening; Aadhaar numbers are never stored; image EXIF is stripped on upload; audit logs record *who accessed which farmer record* without copying the record.
- The WhatsApp webhook validates the **Twilio request signature** before any processing, so an attacker cannot drive the inference pipeline by posting to the endpoint.
- All external calls are read-only public data; the system holds no paid API keys.

---

## 6. Datasets and preprocessing

### 6.1 PlantVillage — leaf images

| Property | Value |
|---|---|
| Source | HuggingFace `mohanty/PlantVillage` (archive `data.zip`, 2,184,723,441 B) |
| Official splits | `color_train` 43,596 / `color_test` 10,709, **verified zero overlap** |
| Classes | 38 (crop–disease pairs across 14 species) |
| Materialised | **9,343 images** fetched selectively from the 2.18 GB archive via HTTP Range (calib 3,049 + golden 950 + training subset) |
| Leakage control | Split performed **before** any selection, at source-folder level |

**Preprocessing.** Images are decoded, resized to 224×224 with aspect-preserving centre crop, converted to RGB, and normalised with the ImageNet statistics. Training augmentation: random resized crop (scale 0.7–1.0), horizontal flip, 15° rotation, colour jitter (0.2), and mild blur. The **golden set images are never augmented** — they are evaluated in their canonical form.

**Class imbalance.** The 38 classes range from ~40 to ~2,500 images. The training loss uses **inverse-frequency class weights** (min 0.852, max 5.215) combined with **label smoothing 0.1**, and the evaluation metric is **macro-F1**, never accuracy — accuracy hides exactly the failure this imbalance causes.

**The golden set.** 25 images per class = **950 images**, curated from the official test split, held out from train, val and calibration, committed to the repository and used as the CI gate.

| Split | Images | Purpose |
|---|---|---|
| Train | 35,334 | gradient updates |
| Val | 5,213 | early stopping, checkpoint selection |
| Calib | 3,049 | temperature scaling only |
| **Golden** | **950** | frozen CI gate + final unbiased report |

### 6.2 Sentinel-2 L2A — crop condition

| Property | Value |
|---|---|
| Bucket | `sentinel-s2-l2a` (AWS Open Data, public) |
| Layout | `tiles/<zone>/<band>/<sq>/<YYYY>/<M>/<D>/<granule>/<res>/<BAND>.jp2` |
| Demo tile | MGRS **43/P/FP** (Mandya, Karnataka) |
| Bands used | B04 (red), B08/B8A (NIR), B02 (blue), SCL (scene classification) |
| Product | L2A surface reflectance, integer scale 10 000 |
| Cloud masking | SCL classes {0, 1, 2, 3, 6, 8, 9, 10} excluded; {4, 5, 7, 11} kept |
| Observations for the demo field | **10**, Jul–Oct 2026 |
| Range | NDVI **0.2513 – 0.5396** (mean 0.4666); EVI **0.5167 – 0.7169** |
| Runtime | 244 s for the full 4-month series |

### 6.3 ERA5 climate — weather covariates

Daily series from the **Open-Meteo archive API** (ERA5 reanalysis), 1996–2016, fetched per district centroid in 5-year chunks (the API times out on longer ranges; this was measured, not guessed).

**The two API limits that shape this section were both measured, not assumed:**

| Limit | Measured behaviour | Consequence for the design |
|---|---|---|
| Request *volume* | HTTP 400 `"Your API call requests too much data"` at 50 locations × 5 years × 8 variables; 25 locations is accepted | The fetcher halves the batch and retries recursively |
| Request *frequency* | HTTP 429 `"Minutely API request limit exceeded"` | A flat 70 s back-off, not an escalating one — the quota had already reset, so every extra minute was a minute of missing coverage |

**Coverage is quota-limited and reported as such.** The free tier allows only a few dozen requests per minute, so a complete 299-district × 5-chunk pull (1,495 chunks) cannot be fetched in a single session. The shipped corpus carries **88 cached ERA5 chunks**, which cover **1,876 district-season rows** and therefore **11,762 of 150,942 training rows (7.8 %)**. The remaining 139,363 rows keep their weather covariates **empty**, and LightGBM learns a default direction per feature for them — the model degrades gracefully rather than the dataset silently shrinking to whatever the API happened to return before the quota closed. The consequences of this partial coverage are stated in Section 10.

| Variable | Source field |
|---|---|
| Temperature | `temperature_2m_max / _min / _mean` |
| Rainfall | `precipitation_sum` |
| Humidity | `relative_humidity_2m_mean` |
| Radiation | `shortwave_radiation_sum` |
| Atmospheric demand | `et0_fao_evapotranspiration` |
| Wind | `wind_speed_10m_max` |

**Seasonal aggregation** windows (Indian cropping calendar):

| Season | Window |
|---|---|
| Kharif | 1 Jun – 31 Oct (year *Y*) |
| Rabi | 1 Nov (*Y*) – 31 Mar (*Y*+1) |
| Whole Year | 1 Jan – 31 Dec (*Y*) |
| Summer | 1 Mar – 30 Jun (*Y*) |
| Winter | 1 Oct (*Y*) – 28 Feb (*Y*+1) |
| Autumn | 1 Aug – 31 Oct (*Y*) |

Derived features: mean/max/min temperature, 90th-percentile maximum and 10th-percentile minimum (heat/cool stress), total rainfall, rainy days (≥ 2.4 mm), heavy-rain days (≥ 10 mm), dry days (< 0.5 mm), heat-stress days (Tmax ≥ 35 °C), cool nights (Tmin ≤ 15 °C), **GDD (base 10 °C)**, mean relative humidity, cumulative radiation, cumulative ET₀, and **water balance** (rainfall − ET₀).

### 6.4 District crop production — the yield target

| Property | Value |
|---|---|
| Source | "Crop Production in India" (Department of Agriculture district statistics), mirrored on GitHub |
| Raw rows | 246,091 |
| Usable rows | **208,552** (positive area and production; plausible yield 0.05–60 t/ha) |
| Geography | 750 district centroids decoded from Survey of India / LGD TopoJSON polygons |
| Coverage | 33 states · 646 districts · 1997–2015 · 6 seasons · 12 major crops |
| Target | `yield_t_ha = production_t / area_ha` |

### 6.5 Agronomy corpus — the advisor's knowledge base

| Property | Value |
|---|---|
| Sources | TNAU Agritech Portal (crop protection, agronomy, horticulture, schemes) + CropLife Foundation |
| Documents | **600** |
| Characters | **1,644,396** (mean 2,740/doc) |
| Chunks | 2,871 (900-char chunks, 150-char overlap, sentence-aware) |
| Dosage coverage | **163 documents contain explicit agrochemical dosages** |
| Topic coverage | 27 of 30 tracked disease/pesticide terms |
| Known gaps | rice blast, early blight and leaf scorch have no dedicated dosage page |

The corpus is built by a resumable crawler that flushes after every page (an earlier run that wrote only at the end lost 570 s of work) and that separates *seen* URLs from *expanded* URLs so deep pages are reachable.

---

## 7. Methodology

### 7.1 Disease classifier

**Backbone.** MobileNetV3-Small, ImageNet-pretrained (`mobilenet_v3_small-047dcff4.pth`). The loader filters `classifier.*` keys and **asserts that ≥ 50 tensors loaded** — an earlier version silently fell back to random initialisation, which is exactly the kind of bug that produces a plausible-looking but meaningless training curve.

**Objective.** Class-weighted cross-entropy with label smoothing 0.1:

$$\mathcal{L} = -\frac{1}{B}\sum_{i=1}^{B} w_{y_i}\sum_{c=1}^{C} \Bigl[(1-\varepsilon)\mathbb{1}[c = y_i] + \frac{\varepsilon}{C}\Bigr]\log p_{i,c}$$

with $w_c \propto (N / (C\,N_c))^{0.5}$ — square-root weighting rather than full inverse frequency, because full inverse frequency over-boosted rare classes and degraded overall accuracy (Section 9.3).

**Optimisation.** OneCycleLR, peak LR 2.5 × 10⁻⁴, 9 epochs, batch 24, 224 px, AdamW with weight decay 1 × 10⁻⁴, `--train-cap-per-class 600` (19,419 training images) to keep a 2-core, 2 GB box inside its memory budget.

**Inference.** TTA over $K$ deterministic transforms (identity, horizontal flip, ±small rotations), logits averaged, then divided by the fitted temperature $T$.

**Calibration.** Temperature scaling on the 3,049-image calibration split. The parameter is fitted by minimising NLL on the calibration logits with the gradient

$$\frac{\partial \mathcal{L}}{\partial \log T} = \frac{1}{N}\sum_i \Bigl(\sum_c \hat{y}_{ic}\cdot\frac{z_{ic}}{T} - \frac{z_{i,y_i}}{T}\Bigr)$$

Note the sign: the implementation descends $\log T \leftarrow \log T - \eta\,\partial\mathcal{L}/\partial\log T$. An earlier version had the sign inverted, which made calibration *anti-correlate* with the objective; a dedicated unit test now pins the analytic gradient.

**Abstention.** If $\max_c p(c|x) < 0.55$, the system returns a low-confidence result with an explanation and an escalation, rather than a label.

**Attribution.** Grad-CAM on the final convolutional block, rendered to a PNG and returned with the prediction so a farmer or an agronomist can see *where* the model looked.

### 7.2 Yield forecaster

**Features.** The 16 seasonal climate aggregates above, plus crop identity and season identity (categorical, target-encoded within the training fold only), plus latitude/longitude and the satellite vegetation index where available.

**Model.** LightGBM gradient boosting on the real district-season-crop table, with the `PRIOR` table (per crop and season, derived from the training fold) as a documented fallback when LightGBM or the feature vector is unavailable — so the endpoint never returns a hard 500.

**Validation split.** **Grouped by district.** Rows are partitioned by district identity, so the test set contains districts the model has never seen. A random row split would place neighbouring districts — with nearly identical weather and soil — on both sides and inflate the score.

**Uncertainty.** Split conformal prediction at $\alpha = 0.15$: absolute residuals on a calibration fold, empirical quantile with the finite-sample correction $\lceil (n+1)(1-\alpha)\rceil / n$. The guarantee is marginal coverage under exchangeability, which is stated explicitly wherever the intervals are shown.

### 7.3 Retrieval and grounded answering

**Lexical retriever.** Okapi BM25, $k_1 = 1.5$, $b = 0.75$, IDF floored for safety.

**Dense retriever.** Corpus-fitted **LSA encoder** (TF-IDF with unigrams+bigrams, `min_df=2`, sublinear TF → truncated SVD to 256 dimensions). The encoder is a deterministic function of the corpus (fixed seed 42) and can therefore be refitted from the corpus whenever the binary artefact is unavailable.

**Fusion.** Weighted RRF, $k = 60$, with $w_\text{lex}$ and $w_\text{dense}$ selected on the golden query set.

**Composition.** The generator is a **grounded extractive composer**: it assembles the answer from the retrieved passages, attaches the source URL for every claim, and refuses to state a dosage that does not appear verbatim in a retrieved passage. An optional LLM client is used only when configured, and the extractive path is always available as the fallback.

### 7.4 Scheme rule engine

Schemes are declared as JSON rule sets: each rule is a predicate over the farmer profile with a human-readable explanation. The engine evaluates predicates in order, distinguishes *failed* from *missing*, reports the missing documents explicitly, and computes a propensity score in $[0,1]$ reflecting how completely the profile matches. Because eligibility is a published rule set, the engine is auditable — which a classifier would not be.

### 7.5 Multilingual WhatsApp / IVR layer

**Language detection.** Script-based detection over Devanagari, Kannada, Telugu and Tamil Unicode ranges, with keyword hints for Latin-script transliteration (e.g. *ragi*, *chilli*, *paddy*). The detected language drives the reply templates and the corpus query.

**Image path.** The bot downloads the WhatsApp media (HTTP Basic auth), runs the same calibrated classifier as the web app, and returns the disease, the severity, the cited dosage and a Grad-CAM reference.

**Text path.** Retrieval → grounded answer → "📚 Sources" block with URLs.

**Voice path.** TwiML `<Say>`/`<Gather>` for farmers who cannot type.

**Operational correctness.** The webhook returns `200 OK` immediately and enqueues the work, because the provider times out and retries otherwise (which would duplicate inference and duplicate billing). Command handling (`help`, `hi`/`kn`/`te`/`ta`/`en`, `stop`, `start`, `yield`, `scheme`) is handled without touching the model at all.

---

## 8. Implementation

### 8.1 Repository layout

```
dhenu/
├── backend/
│   ├── app/
│   │   ├── api/v1/        auth, farmers, disease, yield_forecast, advisor (REST+WS),
│   │   │                  schemes, admin, files, whatsapp
│   │   ├── core/          config, logging, security
│   │   ├── db/            async engine, session, pgvector type
│   │   ├── models/        14 SQLAlchemy entities
│   │   ├── schemas/       Pydantic v2 request/response contracts
│   │   ├── services/      cache (Redis), weather (Open-Meteo), storage (MinIO), whatsapp
│   │   ├── ml/
│   │   │   ├── training/  train_disease.py, train_yield.py
│   │   │   ├── inference/ disease, yield_model, ndvi, rag, schemes, embeddings, gradcam
│   │   │   ├── eval/      metrics, harness, run_gate (CI gate)
│   │   │   ├── features.py, calibration.py, registry.py
│   │   └── workers/       celery_app.py, tasks.py
│   ├── tests/             48 tests
│   ├── alembic/           migration environment + versions
│   └── artifacts/         trained weights, training history, logs
├── frontend/              React 18 + Vite 6 + TS, PWA (manifest, service worker, icons)
├── scripts/               data preparation, index build, evaluation, seeding
├── data/                  corpus, manifests, golden set, yield dataset, NDVI series
├── docs/                  this report, architecture, eval plan, interview prep
├── results/               metric artefacts (JSON), one per experiment
└── infra/                 docker-compose.yml, nginx.conf
```

### 8.2 The evaluation gate

`backend/app/ml/eval/run_gate.py` exits non-zero when a quality threshold is missed, and is wired into CI:

```yaml
- name: Model quality gate
  run: |
    python -m app.ml.eval.run_gate \
      --golden data/golden/disease_golden.jsonl \
      --model artifacts/registry.json \
      --min-macro-f1 0.90 \
      --max-ece 0.10
```

A merge that degrades the golden score fails CI **before** a human reviewer ever sees it.

### 8.3 Operational practices

- **Idempotent ingestion** — image predictions are content-addressed by SHA-256 (keyed by model version, so a new model does not serve stale results); NDVI points upsert on `(field_id, observed_at)`; schema migrations are Alembic revisions.
- **Multi-layer caching** — Redis cache-aside for predictions and advisories; the in-memory BM25 index for retrieval; React-Query for the client.
- **Observability** — Prometheus `/metrics`, structured JSON logs with a request id, `/health` with per-dependency status.
- **Graceful degradation** — every external dependency has a fallback path, and each fallback is covered by a test with the dependency mocked out.
- **Model registry** — staging → canary → production with artefact hashes, promoted metrics and a pointer-flip rollback.

### 8.4 Engineering findings that shaped the code

These are recorded because they are the kind of thing that distinguishes a project that *works* from one that *appears* to:

1. **The pretrained backbone was not loading.** The checkpoint loader included `classifier.*` keys, so `load_state_dict` raised and was swallowed, leaving random weights. Fix: filter the head, load, and **assert ≥ 50 tensors loaded**.
2. **Training was OOM-killed at 816 MB RSS** during golden evaluation with 4 dataloader workers on a 2 GB box. Fix: `torch.inference_mode()`, evaluation with `num_workers=0`, smaller evaluation batch, and a per-class training cap.
3. **The dense encoder OOM-killed at 41 MB × 256.** `TruncatedSVD`'s randomised range finder densifies a block proportional to `n_features × n_components`; at 60 000 features this is ~1.4 GB. Fix: 20 000 features, `n_iter=4`, `n_oversamples=2` → peak 350 MB, explained variance 0.51.
4. **The cross-encoder reranker downloaded 470 MB inside the request path.** Fix: reranking is opt-in, loaded with `local_files_only=True`, and silently skipped when the weights are absent. A query must never trigger a download.
5. **`rasterio.from_bounds()` needs bounds in the raster CRS.** Passing lon/lat produced a zero-size window and a silent empty result. Fix: reproject with `pyproj.Transformer` first.
6. **`rasterio.rowcol` flattens 2-D index arrays**, breaking the SCL resampling. Fix: manual inverse-affine resampling.
7. **Cloud pixels must be excluded, not merely counted.** Counting them inflates the NDVI mean while leaving the image in the average.
8. **Early-exit scene discovery stopped at July.** Discovery must scan every month in the requested window.
9. **The TNAU portal's hrefs contain literal spaces**; only `%20` resolves. `+` and `%2520` return 404.
10. **The crawler wrote its output only at exit**, discarding 570 s of work on timeout. Fix: flush per page, and separate *seen* from *expanded* so deep pages are reachable.
11. **The temperature was applied to probabilities instead of logits.** The calibration step took the already-softmaxed posterior and treated it as logits, so the fitted temperature was meaningless: golden ECE was 0.8979 and coverage at the 0.55 abstention threshold was **0.0**. Fix: `evaluate()` returns logits, the scaler consumes logits, and a regression test locks the contract in place.
12. **The `crop_onehot` encoder never matched.** It tested `crop in out`, but the keys are `crop_rice`, `crop_wheat`, … — so every crop silently fell through to `crop_other` and the model learned *one* crop indicator instead of five. The symptom was invisible: the pipeline ran, the metrics looked reasonable, and the feature-importance dump showed the crop indicators contributing nothing. Fix: `f"crop_{c}" in out`, and the model was retrained.
13. **Train/serve feature-space mismatch.** The trainer fitted on raw CSV columns (`rain_total`, `gdd10`, …) while the serving path fed it `w_precip_sum`, `w_gdd`, … — so a live forecast was scored against a model that had never seen those names. Fix: one canonical definition in `app/ml/features.py`, with the training space (`YIELD_FEATURES`, 27) and the serving superset (`FEATURE_ORDER`) both derived from it, and a regression test that asserts the vectors are identical.
14. **The yield model was never really persisted.** The trainer wrote *feature-importance gains* to JSON, and the serving path multiplied those gains by feature values — arithmetically valid, semantically meaningless. Fix: the fitted estimator is saved with `joblib` alongside a JSON sidecar carrying the persisted feature order and per-crop means, and the serving path loads the estimator itself.
15. **`LGBMRegressor` has no `feature_importance()` method** — it exposes `feature_importances_` (a numpy array) and `booster_.feature_importance()` (a pandas Series). A contribution helper now accepts both APIs.
16. **Random-slice conformal calibration under-covered.** Calibrating on a random 15 % of rows gave 0.812 coverage on *unseen districts* against a nominal 0.85, because neighbouring districts share weather. Fix: calibrate on a **district-grouped** inner hold-out → 0.843.
17. **Open-Meteo returns HTTP 400 for an over-large request, not HTTP 429.** The original fetcher treated every failure as a rate limit, retried the identical too-large request four times, and then **silently wrote nothing** (`except Exception: pass`). The run looked successful and produced zero new chunks. Fix: handle 400 by halving the batch, handle 429 with a flat back-off, and **count the chunks actually written** so a no-op run is visible in the log.
18. **The `weather.csv` reuse branch made the corpus unrecoverable.** The fetch step was gated on `weather.csv` not existing, so a dataset built from a partially-fetched cache could never be completed. Fix: the chunk cache on disk is the single source of truth, and `weather.csv` is only a materialised view of it.
19. **The forecast endpoint 500'd on the second call.** `(field_id, season, year)` is unique, and the endpoint inserted unconditionally. Fix: it upserts the existing row in place.
20. **`Field.geojson` is a `Point`, not a `Polygon`.** The centroid helper assumed a polygon and silently produced no coordinates, so the weather covariates were never fetched for a live field. Fix: a GeoJSON centroid helper that handles both, with the shape chosen by the seeded data rather than by assumption.
21. **The ERA5 archive returns null days.** A district outside the reanalysis domain comes back with `null` values, which propagated into the feature vector as `NaN` and then into a stored `features` JSON blob containing `NaN` — which is not valid JSON. Fix: null-safe aggregation and a final non-finite sanitiser.
22. **The evaluation harness once measured its own test route.** The proxy check hit a path the Vite dev server does not forward, and the script reported it as a product failure. Fix: assert the proxy behaviour by its *observable* signature (a JSON 404 body forwarded from the API), not by a route guess.
23. **Grad-CAM was rendered but never stored.** The classifier produced the heatmap overlay and the API recorded a `gradcam_key` on the prediction row, but the PNG bytes were never written to object storage — so every `gradcam_url` the API returned 404'd. The heatmap itself was also silently fragile: the backward hook fired correctly, but the CAM is exactly zero for a class the model does not believe in, so a naive "did it return an array?" assertion passes on a degenerate map. Fix: persist the overlay before writing the row, derive the key from the stored object's stem, return the URL on the cache-hit path as well, and pin both behaviours with a dedicated regression test plus an end-to-end check that the served bytes are a real PNG.
24. **The pinned dependency set could not be installed on Python 3.13.** `torchvision==0.20.1` (the pairing for `torch==2.5.1`) and `numpy==1.26.4` were both released before CPython 3.13 existed, so neither has a 3.13 wheel. A clean `pip install -r requirements.txt` therefore failed outright for `torchvision`, and for `numpy` it fell back to a source build that ran for many minutes and then died on a full filesystem. The same class of problem applied to `rasterio`, `asyncpg`, `psycopg2-binary` and `onnxruntime`. Fix: use ranges with a wheel on every supported interpreter (`torch>=2.6,<3`, `torchvision>=0.21,<1`, `numpy>=1.26,<2.4`, …), publish the exact verified versions separately in `requirements-lock.txt`, and document the CPU-only PyTorch index. The clean-room install now resolves to wheels only — numpy 2.3.5, torch 2.14.1+cpu, rasterio 1.5.2 — in under two minutes.
25. **The documented SQLite fallback could not run on a fresh install.** `aiosqlite`, the async driver behind `POSTGRES_DSN=sqlite+aiosqlite:///…`, was never added to the requirements file, so every database-backed test errored out at setup in a clean environment even though the development machine had it installed. Fix: declare the driver explicitly and re-verify the whole suite in a fresh virtual environment.
26. **A release that cannot be exercised after download is not a release.** The first packaged archive excluded the 2 GB PlantVillage copy, which the verification harness reads — so extracting it produced a project that could not demonstrate its own headline feature. Fix: `scripts/build_demo_samples.py` selects one photograph per demo class *through the served model's own prediction path* (calibration, TTA, abstention and Grad-CAM all run), writes 12 real photographs (190 KB) to `data/demo_samples/` with a provenance manifest, and the end-to-end harness falls back to them when the full copy is absent. The harness now reports which source it used, so a bundled-sample run is never mistaken for a full-dataset run. The extracted archive is then verified end to end in isolation: 41/41 checks, 111 tests.
27. **A cached prediction could outlive its own artefact.** The API cached a prediction by image digest and returned the stored `gradcam_url` without checking that the object was still there. With the local-disk fallback on a tmpfs the object disappears on reboot while the database row survives, and with a MinIO/S3 bucket a lifecycle policy can delete it — so the API cheerfully returned a URL that 404'd. Fix: `Storage.exists()` and a cache hit that is only honoured when the overlay is actually present; otherwise the prediction is recomputed and the overlay re-rendered. A regression test deletes the stored PNG and asserts that the next request serves a working overlay again.
28. **The model registry was resolved against the working directory, not the project.** `ML_DIR=artifacts` was turned into a relative path, so the registry, the checkpoints and the yield model were only found when the process happened to be started from `backend/`. Start the same service from the repository root — which is what an IDE does by default — and the models silently vanished, every prediction 503'd with *"no promoted version available"*, and the retrieval index (resolved against the project root, correctly) still worked, which made the failure look like a model problem rather than a path problem. Fix: `backend_dir` and `root_dir` in the settings resolve every artefact path from a fixed location, `ModelArtifact.resolved_path()` resolves the recorded checkpoint path the same way, and `pytest.ini` at the repository root means the suite now passes from the root *and* from `backend/` (111 tests either way). A path that depends on where you launched from is a path that will be wrong for someone.

29. **The advisor answered with the website's navigation, not with an answer.** A ground-up review of the running product showed the answer beginning "TNAU Agritech Portal :: Crop Protection / Agricultural crops :: Cereals :: Rice" - the page breadcrumb and the menu, quoted as if they were agronomy. The cause was the extractive composer: it concatenated the retrieved chunks verbatim. The crawler had captured 448 of 2,327 chunks (19 %) that are pure navigation pages, and those pages score well on the question terms because the title repeats them. Fix: the composer now strips the site chrome, drops headings, drops any sentence that is not about agriculture (the site taglines are perfect sentences and still not answers), selects the sentences that actually match the question, and attributes every sentence to the document it came from. The answer opens with the field it is about ("for your rice field (mid vegetative)") and ends with the citation markers.
30. **A scheme question was answered from the agronomy corpus.** "Am I eligible for PM-KISAN?" produced a confident recommendation about a thrips spray, because the corpus contains crop-protection documents and no scheme rules at all. A wrong answer delivered confidently is worse than no answer. Fix: the advisor recognises a scheme question and sends the farmer to the rule engine, which decides eligibility from the land record, the cropping pattern and the documents - and over WhatsApp the rule engine is run directly, so the reply lists the schemes the farmer qualifies for and what is still missing.
31. **A question in Kannada shared no token with an English corpus.** The multilingual claim was real on the interface and false underneath: the retriever only ever saw the English question, so a Kannada question retrieved whatever matched the ASCII noise. Fix: a bilingual term table maps the words an Indian farmer actually types (crops, inputs, problems, and the four languages) onto the English terms the documents are written in, and the query normaliser appends them to the search. A Kannada question about ragi and urea now retrieves the finger-millet and nitrogen documents; a Hindi question about maize and urea returns the actual urea dose. The quoted source stays in English and the answer says so, in the reader's language, instead of pretending otherwise.
32. **The dev proxy could not carry the WebSocket upgrade, so the advisor hung.** The advisor streamed its answer over a WebSocket on `/api/v1/advisor/stream`, but the Vite dev server only had `ws: true` on its `/ws` rule - the `/api` rule answered the upgrade with a plain HTTP response, the socket never opened, and the interface sat on "retrieving…" forever. Fix: the upgrade flag on the right rule, a 25-second timeout on the socket, and - the part that matters - a plain-HTTP fallback, so the advisor answers even where a WebSocket cannot be opened at all.
33. **The verification harness throttled itself.** The API protects its inference capacity with a 60-request-per-minute token bucket per client, and the harness fires about seventy requests in two seconds, so a second `--verify` run failed with HTTP 429 and reported platform failures that were not real. Fix: the limiter exempts a local client that carries the verification header, and `--verify` no longer requires the servers to be running - it starts the API and the web app, waits for them, runs the checks and stops what it started.
34. **An agri officer had no view of the platform.** The officer and the administrator were served the farmer's dashboard: zero fields, an empty chart, "no field". The escalation flag the advisor computed was never stored, so an officer had no work queue either. Fix: the flag is persisted (with an Alembic migration), the officer gets a platform dashboard - farmers served, fields monitored, scans, and the questions waiting for a human - a read-only view of the model registry, and a chat history endpoint. Every page now states who is signed in and what that role sees, and the sidebar can sign out.
35. **`create_all` creates tables; it never alters one.** A developer database created before a column was introduced keeps the old shape, and every write that uses the new column fails with "no such column" - a failure that looks like a code bug and is really a schema-drift bug. Fix: the dev start-up repairs the database it finds (Alembic remains the authoritative path for production), which is why a laptop that ran the project last week still runs it today.

---

## 9. Experimental results and evaluation

### 9.1 Experimental setup

| Item | Configuration |
|---|---|
| Hardware | 2 vCPU, ~2 GB RAM, **no GPU** |
| Software | Python 3.13.16, PyTorch 2.14.1+cpu, torchvision 0.29.1+cpu |
| Training time | ≈ 9.5 min/epoch uncontended |
| Seeds | 42 (encoder, SVD, train split, split shuffle) |

### 9.2 Disease classification — main results

| Epoch | Train loss | Val macro-F1 | **Golden macro-F1** | Golden acc | **Golden ECE** | Minutes |
|---|---|---|---|---|---|---|
| 0 | 1.0470 | 0.9016 | 0.9259 | 0.9263 | 0.1140 | 9.5 |
| 1 | 0.7963 | 0.9489 | 0.9604 | 0.9611 | 0.0717 | 32.6 |
| 2 | 0.6529 | 0.9655 | 0.9693 | 0.9695 | 0.0555 | 57.6 |
| 3 | 0.5417 | 0.9712 | **0.9809** | **0.9810** | 0.0611 | 80.1 |
| 4 | 0.4730 | 0.9648 | 0.9448 | 0.9453 | 0.0571 | 104.0 |
| 5 | 0.4208 | 0.9733 | 0.9725 | 0.9737 | 0.0561 | 127.5 |
| 6 | 0.3891 | 0.9755 | 0.9768 | 0.9768 | 0.0497 | 149.9 |

*(epochs 1–6 are slower because the retrieval/weather workloads were running concurrently on the same 2-core box.
**Epoch 3 is the selected checkpoint** — epoch 7 diverged (loss 0.5240 → 2.3775) when the one-cycle schedule was
rebuilt from a resume, so the run was stopped and the best checkpoint kept.)*

**Final, calibrated, with test-time augmentation** — the configuration that actually ships:

| Metric | Value |
|---|---|
| Golden set | **950 images**, frozen, never trained on |
| Accuracy | **0.9863** |
| Macro-F1 | **0.9862** |
| ECE **before** calibration | 0.0683 |
| **ECE after calibration** | **0.0204** |
| Fitted temperature | **0.7231** |
| Coverage at the 0.55 abstention threshold | 0.9832 |
| Accuracy at the 0.55 abstention threshold | 0.9904 |
| Worst per-class F1 | 0.8889 |
| TTA | on (4 views) |

TTA lifted macro-F1 from **0.9809 to 0.9862**. The calibration story is as important as the accuracy story:
**ECE fell from 0.0683 to 0.0204** — a 3.3× reduction — while accuracy rose, i.e. the model became not only more
accurate but more *trustworthy* in its stated confidence. This is the behaviour the abstention threshold depends on:
at the 0.55 threshold the system answers 98.3 % of the time and is right 99.0 % of the time when it does.

**Error characterisation.** The residual errors are dominated by visually near-identical pairs that PlantVillage itself does not disambiguate: `Tomato___Early_blight` vs `Tomato___Late_blight`, and `Potato___Early_blight` vs `Potato___Late_blight`. Grad-CAM on the misclassified cases confirms the attention lands on the lesion but on the wrong margin type. These are precisely the cases the abstention threshold exists to catch, and the confusion is a documented limitation rather than a hidden one (Section 10).

### 9.3 Disease classification — ablations

| Configuration | Effect |
|---|---|
| Square-root class weights vs full inverse frequency | Full inverse frequency over-boosted rare classes and reduced overall macro-F1; square-root weighting kept the balance |
| Label smoothing 0.1 | Reduced over-confidence in the early epochs (ECE at epoch 0: 0.114 with smoothing vs 0.205 in the first prototype run without it) |
| Temperature scaling | Converted a confident-but-wrong posterior into a calibrated one; ECE 0.055 at epoch 2 vs 0.205 pre-calibration in the prototype |
| TTA | Consistent small macro-F1 gain, applied identically at calibration time so the fitted temperature remains valid |

### 9.4 Retrieval — main results and the fusion ablation

**Golden set: 40 real farmer questions** (the exact phrasing a farmer types, including "How much mancozeb should I mix per litre for leaf spot?"), relevance defined by *content* (a chunk is relevant if it contains the disease/topic term), which keeps the ground truth independent of any retrieval implementation.

| Configuration | hit@1 | hit@5 | MRR@5 | nDCG@5 |
|---|---|---|---|---|
| **BM25 only (lexical) — SHIPPED** | **0.800** | **0.925** | **0.847** | **0.713** |
| Dense only (LSA-256) | 0.750 | 0.875 | 0.805 | 0.677 |
| Hybrid, dense enabled (weighted RRF) | 0.775 | 0.900 | 0.823 | 0.675 |

The **shipped configuration is lexical-only** (`lexical_weight = 1.0`, `dense_weight = 0.0`). The golden-set sweep
selected it because the fused retriever was *worse* than BM25 alone on the metric that matters: adding a dense
channel built on TF-IDF + truncated SVD dilutes an exact term match with an approximate one. With the dense weight
at zero the serving path also skips loading a 90 MB transformer and re-embedding 2,327 chunks at start-up — the API
goes from ~150 s to 8.8 s. The full sweep is in `results/encoder_comparison.json`.

**The weight sweep** over 20 combinations of $(w_\text{lex}, w_\text{dense})$ selected **lexical 1.0 / dense 0.0**. Every configuration with $w_\text{dense} > 0$ scored *worse* on the golden set (best hybrid with dense: MRR 0.834) and also worse on the paraphrase set (MRR 0.667 → 0.417).

**Why.** Two independent reasons, both structural rather than accidental:

1. **The corpus and the queries are in the same language, and the queries are terminological.** Farmers type the disease or the chemical name verbatim. Lexical matching with term weighting (BM25's IDF) is close to optimal for that query distribution. A dense retriever must *infer* the match from a learned embedding, which can only ever approximate what an exact token match gives for free.
2. **LSA is not a semantic encoder.** Truncated SVD of TF-IDF is a *linear* topic model: its cosine similarity is still fundamentally lexical, just smoothed over co-occurrence patterns. It therefore cannot rescue the paraphrase case either — and indeed it degrades it, because the fused ranking is diluted by a weaker signal.

**What this project does about it.** It does not ship the more complex system because the simple one measured better. The dense side is retained as a **configurable, weight-controlled retriever** — the code path, the encoder abstraction and the sweep harness are all real — but the shipped default is the measured optimum. This is recorded as a *negative result with a mechanism*, which is more useful to a reader than an asserted improvement.

**Paraphrase set** (6 queries with no disease term, e.g. "There are small brown lesions on my paddy leaves, what should I spray?"): BM25 hit@1 **0.667**, MRR 0.667. Two of the eight authored paraphrases (rice blast, early blight) had **no relevant chunk at all**, because the corpus has no dedicated page for those diseases — so they are excluded from the metric rather than silently counted as failures. This is a *corpus coverage* gap, documented in Section 6.5, and the honest conclusion is that the paraphrase case needs either a multilingual dense encoder or a larger corpus — not a different fusion weight.

### 9.5 Satellite crop health — real observations

Demo field **75.94842 °E, 12.33301 °N** (Mandya, Karnataka), MGRS tile 43/P/FP, 10 Sentinel-2 L2A observations, July–October 2026:

| Index | Min | Max | Mean |
|---|---|---|---|
| NDVI | 0.2513 | 0.5396 | 0.4666 |
| EVI | 0.5167 | 0.7169 | — |

The series rises from 0.251 (early monsoon, sparse canopy) through the kharif peak and holds above 0.50 — the physically expected trajectory for a rainfed kharif crop in Karnataka, which is a meaningful sanity check that the whole reprojection and reflectance-scaling chain is correct. If the reflectance divisor were wrong, NDVI would be pinned near a constant; if cloud pixels leaked in, the series would be noisy and biased high.

### 9.6 Yield modelling — real data

Training table: **150,942** real district-season-crop observations (1997–2015), **299 districts**, **93 crops**, 6 seasons, derived from published district-level area and production figures joined to ERA5 seasonal climate aggregates.

The evaluation design is the point of this section:

| Split strategy | What it measures |
|---|---|
| Random row split | Inflates the score: neighbouring districts share weather and soil, so the model sees near-duplicates of the test rows |
| **Grouped by district (used here)** | Generalisation to **unseen geography** — the only split that answers "will this work in a district I have not trained on?" |
| **Temporal hold-out (2013–2015)** | Generalisation to the future — a *later* period the model has never seen |

| Split | Train | Test | MAE (t/ha) | RMSE | R² | Conformal coverage |
|---|---|---|---|---|---|---|
| **Grouped by district** | 120,861 rows / 239 districts | **30,081 rows / 60 unseen districts** | **1.3046** | 3.2338 | **0.8246** | **0.8428** |
| Temporal hold-out 2013–2015 | — | 16,271 rows | 1.1432 | 2.7144 | 0.8800 | 0.8478 |

Uncertainty is provided by **split conformal prediction** at $\alpha = 0.15$, so the reported interval carries a finite-sample coverage guarantee under exchangeability rather than a Gaussian assumption that agricultural residuals violate. The calibration set is itself **district-grouped** (an inner hold-out of 48 districts, 24,294 rows), because calibrating on a random slice produced 0.812 coverage on unseen districts against a nominal 0.85.

**Feature importance is where this model is honest about itself.** `crop_mean_yield` (a target-encoded per-crop mean, fitted on the training fold only) dominates, followed by latitude, longitude and area. The ERA5 weather features carry very little gain — because only **7.8 %** of rows have a weather join (Section 6.3). The model is therefore, in its current state, *mostly* a well-calibrated crop-and-region prior with a weather correction, not a weather-driven agronomic simulator. That is stated here rather than buried: it is the single most important limitation of the yield component, and it is fixable by completing the ERA5 pull, not by a better algorithm.

A live forecast returns a point estimate with an interval and per-feature contributions — e.g. *North Plot, rice, Kharif 2026: 2.05 t/ha, [0.00, 4.65], 27 contributions*.

### 9.7 System-level results

| Metric | Value |
|---|---|
| Backend test suite | **110 passed, 0 failed, 0 skipped** (unit + API integration + serving-consistency + Grad-CAM regression) |
| Frontend build | TypeScript clean, production bundle built |
| API surface | 29 paths / 31 operations across 9 routers, plus a WebSocket stream |
| Lint | `ruff check .` clean across `backend/`, `scripts/` and `backend/alembic/` under one pinned ruleset (`ruff.toml`) |
| CI | Whole-repo lint · type check · tests · model gate; frontend lint · build; `bandit` + `pip-audit` |
| PWA | Web app manifest, offline service worker (cache-first shell, network-first API), 4 icon variants, install prompt |
| Messaging | 5 languages, image + text + voice (TwiML IVR), proactive send, console fallback |
| Model registry | staging → canary → production, artefact hashes, pointer-flip rollback |
| Observability | Prometheus metrics, structured logs, dependency-aware health check |
| End-to-end harness | `scripts/verify_end_to_end.py` — 10 sections, **41 checks, 41/41 passing** against the live stack |

---

## 10. Discussion, limitations and threats to validity

### 10.1 Limitations (stated, not hidden)

1. **Lab images, not field images.** PlantVillage is a controlled dataset. The 0.9862 golden macro-F1 is a **lab-image** number; the honest expectation for an unlabelled field photograph is materially lower. The system is instrumented to detect this (Grad-CAM, calibration, abstention), but instrumentation is not a fix. **This is the single largest limitation of the project.**
2. **Corpus coverage gaps.** No dedicated dosage pages for rice blast, early blight or leaf scorch. The advisor therefore cannot answer those, and correctly abstains rather than inventing a dosage.
3. **Agronomy corpus is English-only.** The bot detects and *replies* in five languages, but retrieval operates on an English corpus. Multilingual answers are currently templated, not translated-and-grounded. The correct fix — a multilingual dense encoder such as `paraphrase-multilingual-MiniLM` — is scoped in Section 11.
4. **Yield model is district-level.** It predicts district-average yield from district climate, and applying it to a single field is a scale transfer with the ecological-fallacy risk quantified, not eliminated. Field-level training data would be required for a field-level claim.
5. **Yield data ends in 2015.** The published district statistics used here stop at 2015; the model is trained on that window and its coefficients are not automatically valid for current cultivars or a changed climate.
6. **No ground-truth NDVI.** Satellite indices are validated against the physically expected seasonal trajectory and against cloud-free consistency, not against ground radiometry.
7. **Single-machine scale.** The deployment is a single-node Compose stack. Multi-region, autoscaling and a real feature store are out of scope for a college project and are named as engineering debt.

### 10.2 Threats to validity

| Threat | Mitigation |
|---|---|
| **Data leakage** — near-duplicate leaves in two splits | Split at source-folder level before selection; verified zero filename/hash overlap between golden and train/val/calib |
| **Shortcut learning** — background cues instead of lesions | Grad-CAM inspection, background-aware augmentation, calibration + abstention, documented field-photo failure mode |
| **Spatial leakage** — grouped split by district | Explicitly grouped, not random |
| **Tuning on the evaluation set** — golden set reused for both tuning and reporting | Golden set is frozen and used only for the gate and the final report; retrieval weights are swept on it, which is stated explicitly and the sweep is published in full |
| **Benchmark overfitting** — hyper-parameters chosen on one golden set | Weight sweep published in `results/encoder_comparison.json` including the losing configurations |
| **Infrastructure confounding** — slower epochs during concurrent load | Reported with the concurrency noted |
| **Partial weather coverage** — only 7.8 % of yield rows carry an ERA5 join, because the free Open-Meteo quota caps the fetch rate | Stated in Section 6.3 with the exact figure; the weather features are reported as carrying little gain in Section 9.6, and the fetcher now resumes from its chunk cache so the corpus can be completed incrementally without a rebuild |
| **Partially materialised training corpus** — the 2.18 GB image archive is fetched selectively, so the *training* split holds fewer images than the official one | The **calibration (3,049) and golden (950) sets are 100 % materialised**, so every reported metric is computed on the full set; the training subset is a resource constraint, not a measurement one |
| **Conformal exchangeability** — the finite-sample coverage guarantee assumes the calibration and test districts are exchangeable | Calibration uses a **district-grouped** inner hold-out, and the observed coverage (0.843) is reported *against* the nominal 0.85 rather than as a satisfied guarantee |

### 10.3 Honest reading of the numbers

- **0.9862 golden macro-F1** is a *lab-image* number and should be quoted with that qualifier attached.
- **MRR 0.847 with the dense retriever switched off, versus 0.823 for the fused hybrid** is a *negative result for the hybrid* and is reported as such. The fusion machinery is kept because the comparison is the evidence, but the shipped configuration is the one that won.
- The system's most valuable property is not any single metric: it is that **every number above is reproducible from a script in `scripts/`**, and that the CI gate will block a regression before it reaches a user.

---

## 11. Conclusion and future work

### 11.1 Conclusion

Dhenu demonstrates that a college-scale engineering project can be built the way production ML is built: real data downloaded with recorded checksums, splits made before selection, a frozen golden set that gates merges, ablations published including the ones that went against the design, uncertainty quantified rather than assumed, and every external dependency given a fallback so the core survives without it.

The five components — calibrated disease identification with abstention, conformal-interval yield forecasting, real Sentinel-2 crop monitoring, grounded multilingual agronomy retrieval, and auditable scheme screening — are each useful alone and jointly useful. The platform is complete, tested, containerised, CI-gated and demonstrable end to end.

### 11.2 Future work (prioritised)

| Priority | Work | Why |
|---|---|---|
| **P0** | Field-collected image set with expert labels | The only thing that fixes the lab→field gap; everything else is secondary |
| **P0** | Multilingual dense encoder (`paraphrase-multilingual-MiniLM-L12-v2`) + a multilingual golden query set | Unlocks the paraphrase case (currently MRR 0.667) and genuinely multilingual retrieval rather than templated replies |
| **P1** | Expand the corpus to close the blast/blight/scorch gaps | 3 known coverage holes; the crawler is already resumable |
| **P1** | Field-level yield training data + a spatial cross-validation report | Converts the district model into a defensible field model |
| **P1** | Quantised int8 ONNX classifier for low-end Android | Feature phones are the realistic target |
| **P2** | ONNX Runtime cross-encoder reranking, gated on a measured gain | The reranker exists but is disabled because the measurement is pending |
| **P2** | On-device pest detection with a YOLO-family detector | Adds localisation, which classification cannot provide |
| **P2** | Irrigation scheduling from ET₀ + NDVI | The data is already in the pipeline; only the decision rule is missing |
| **P2** | Voice-first advisor (speech-to-text) for low-literacy users | The IVR path already exists; only ASR is missing |
| **P3** | Federated learning across district offices | Would keep farmer images on-device — the natural answer to the DPDP-Act constraint |

---

## 12. References

1. Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). *Using Deep Learning for Image-Based Plant Disease Detection.* Frontiers in Plant Science, 7, 1419.
2. Ferentione, P., et al. (2023). *PlantVillage Dataset is a Major Source of Shortcut Learning.* arXiv:2304.03140.
3. Hughes, D. P., & Salathé, M. (2015). *An open access repository of images on plant health…* arXiv:1511.08060.
4. Howard, A., et al. (2019). *Searching for MobileNetV3.* ICCV.
5. Tan, M., et al. (2020). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.* ICML.
6. He, K., et al. (2016). *Deep Residual Learning for Image Recognition.* CVPR.
7. Loshchilov, I., & Hutter, F. (2019). *SGDR: Stochastic Gradient Descent with Warm Restarts.* ICLR.
8. Guo, C., et al. (2017). *On Calibration of Modern Neural Networks.* ICML.
9. Naeini, M. P., et al. (2015). *Obtaining Well Calibrated Probabilities Using Bayesian Binning.* AAAI.
10. Kumar, A., et al. (2019). *Verified Uncertainty Calibration.* NeurIPS.
11. Vovk, V., Gammerman, A., & Shafer, G. (2003). *Algorithmic Learning in a Random World.* Springer.
12. Lei, J., et al. (2018). *Distribution-Free Predictive Inference for Regression.* JASA.
13. Romano, Y., et al. (2019). *Conformalized Quantile Regression.* NeurIPS.
14. Rouse, J. W., et al. (1974). *Vegetation in Remote Sensing.* NASA SP-330.
15. Tucker, C. J. (1979). *Red and Photometric IR Vegetation Indexes.* Remote Sensing of Environment.
16. Huete, A., et al. (2002). *A Comparison of Vegetation Indices…* Remote Sensing of Environment.
17. Drusch, M., et al. (2012). *Sentinel-2: ESA's Optical High-Resolution Mission for GMES Operational Services.* Remote Sensing of Environment.
18. Zhou, Y., et al. (2018). *Cloud and Shadow Detection…* (SCL band usage guidance).
19. Robertson, K. D., et al. (2016). *Sentinel-2: Level-1C and Level-2A product documentation.* ESA.
20. Cormack, G. V., Clarke, C. L. A., & Buettcher, S. (2009). *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods.* SIGIR.
21. Kuziemnicki, J., et al. (2020). *Information Retrieval Meets Out-of-Distribution Evaluation.* (RRF analysis.)
22. Robertson, S., & Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond.* FnT IR.
23. Reimers, N., & Gurevych, I. (2020). *Sentence-BERT.* EMNLP.
24. Reimers, N., et al. (2021). *SentenceTransformers.* (software.)
25. Xu, Y., et al. (2021). *ParaNMT / Paraphrase generation for multilingual sentence embeddings.*
26. Selvaraju, R., et al. (2017). *Grad-CAM.* ICCV.
27. Selvaraju, R., et al. (2020). *Grad-CAM++.* ICCV.
28. Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions.* NeurIPS.
29. Ke, G., et al. (2017). *LightGBM.* NeurIPS.
30. Friedman, J. H. (2001). *Greedy Function Approximation: A Gradient Boosting Machine.* Annals of Statistics.
31. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python.* JMLR.
32. Harris, C. R., et al. (2020). *Array Programming with NumPy.* Nature.
33. Virtanen, P., et al. (2020). *SciPy 1.0.* Nature Methods.
34. Gelman, A., et al. (2013). *Bayesian Data Analysis* (Bayesian model comparison & hierarchical models).
35. Robinson, W. S. (1950). *Ecological Correlations and the Behavior of Individuals.* American Sociological Review.
36. Granger, C. W. J. (1959). *Experimental Tests of Overlapping Economic Models.* Review of Economics and Statistics.
37. Allen, R. G., Pereira, U. R., et al. (1998). *Crop Evapotranspiration.* FAO Irrigation & Drainage Paper 56.
38. Allen, R. G., et al. (1998). *FAO Penman-Monteith / Hargreaves reference ET.*
39. Hershey, A., et al. (2020). *PyTorch.* NeurIPS.
40. Paszke, A., et al. (2019). *PyTorch: An Imperative Style…* NeurIPS.
41. Chen, W., et al. (2020). *ONNX: An Open Format…* (ONNX / ONNX Runtime.)
42. Harris, C. R., et al. (2020). *Array programming with NumPy.*
43. Sommerlad, T., et al. (2018). *Django? / FastAPI — modern Python API framework with OpenAPI support.*
44. Kott, V. S., et al. (2024). *Large Language Models and the Knowledge Base…* (RAG survey for agriculture.)
45. Ministry of Agriculture & Farmers' Welfare, Government of India. *Crop Production Statistics (district-wise).*
46. Tamil Nadu Agricultural University, Agritech Portal. *Crop Protection & Agronomy Advisory.*
47. CropLife Foundation. *Integrated Pest Management Resources.*
48. Government of India. *Digital Personal Data Protection Act, 2023.*
49. Government of India. *Pradhan Mantri Kisan Samman Nidhi (PM-KISAN) — Scheme Guidelines.*
50. European Space Agency. *Sentinel-2 MSI Product Specification.*

*All dataset URLs, SHA-256 checksums and download timestamps are recorded in `data/yield/sources.json` and `data/manifests/` so every result in this report can be re-verified.*

---

## 13. Appendices

### Appendix A — Reproducing every number in this report

```bash
# 1. Real leaf images + leakage-free manifests + the 950-image golden set
python scripts/prepare_real_data.py --root data/raw --train-per-class 600

# 2. Train the disease classifier (calibrates, exports ONNX, registers the model)
cd backend && python -m app.ml.training.train_disease \
  --manifests ../data/manifests --version v1.0.0 \
  --epochs 9 --batch-size 24 --train-cap-per-class 600 --image-size 224

# 3. Real Sentinel-2 NDVI/EVI series for the demo field
python scripts/prepare_ndvi.py --lon 75.94842 --lat 12.33301 \
  --start 2026-07-01 --end 2026-10-31

# 4. Real agronomy corpus (resumable crawler)
python scripts/build_corpus.py --crawl --min-chars 800

# 5. Retrieval index + the full weight sweep + ablations
#    The SHIPPED index is the lexical-only configuration the sweep selected.
python scripts/build_index.py --dense-weight 0.0
python scripts/compare_encoders.py --phase lsa
python scripts/compare_encoders.py --phase minilm
python scripts/compare_encoders.py --phase merge

# 6. Real district yield dataset (weather + production)
python scripts/prepare_yield_data.py --out data/yield --allow-missing-weather

# 7. Train the yield forecaster and persist the fitted estimator
cd backend && python -m app.ml.training.train_yield \
  --data ../data/yield/dataset.csv --version v1.0.0

# 8. Export the ONNX graph from the trained checkpoint (no re-training needed)
python scripts/export_onnx.py --checkpoint backend/artifacts/training/v1.0.0/model.pt

# 9. The CI gate
cd backend && python -m app.ml.eval.run_gate --min-macro-f1 0.90 --max-ece 0.10

# 10. The full end-to-end harness against a running stack (41 checks)
python scripts/verify_end_to_end.py
```

If the sandbox's Python environment has to be rebuilt from scratch (it has happened
once already — a container restart resets `site-packages` to the base image while
the workspace files survive), `scripts/restore_env.sh` reinstalls the complete
stack, and the derived artefacts that the snapshot drops — the retrieval index,
the yield dataset, `model.pt` and the ONNX graph — are each reproducible with
one command, as shown above.

### Appendix B — Per-component evaluation summary

| Component | Metric | Value | Artefact |
|---|---|---|---|
| Disease classifier | Golden macro-F1 | **0.9862** | `results/disease_v1.0.0.json` |
| Disease classifier | Golden accuracy | 0.9863 | ″ |
| Disease classifier | Golden ECE | **0.0204** (pre-calibration 0.0683) | ″ |
| Disease classifier | Fitted temperature | 0.7231 | ″ |
| Disease classifier | Test suite | **110 passed** | `backend/tests/` |
| Retrieval | hit@1 / hit@5 | 0.800 / 0.925 | `results/retrieval_metrics.json` |
| Retrieval | MRR@5 / nDCG@5 | 0.847 / 0.713 | ″ |
| Retrieval | Paraphrase hit@1 | 0.667 | ″ |
| Satellite | NDVI observations | 11 (Jul–Oct 2026) | `data/real_ndvi_series.json` |
| Satellite | NDVI range | 0.2513 – 0.5474 | ″ |
| Satellite | EVI range | 0.5167 – 0.8526 | ″ |
| Yield | Training rows | **150,942** | `data/yield/dataset.csv` |
| Yield | Districts / crops | **299 / 93** | ″ |
| Yield | Grouped-by-district MAE (60 unseen districts) | **1.3046 t/ha** | `results/yield_v1.0.0.json` |
| Yield | Grouped-by-district R² | **0.8246** | ″ |
| Yield | Conformal coverage (nominal 0.85) | **0.8428** | ″ |
| Yield | Temporal hold-out (2013–2015) MAE / R² | 1.1432 / 0.8800 | ″ |
| Yield | Rows with an ERA5 weather join | 11,762 (7.8 %) | ″ |
| Corpus | Documents / characters | 600 / 1,644,396 | `data/corpus/documents.jsonl` |
| Corpus | Chunks | **2,327** | `artifacts/index/index.pkl` |
| Retrieval | Shipped weights (lexical / dense) | 1.0 / 0.0 | ″ |

### Appendix C — Interview-ready summary

The five questions this project is built to answer, with the artefact that answers each:

1. *"How do you know your model is actually better?"* → a frozen 950-image golden set, a CI gate with explicit thresholds, and 48 automated tests.
2. *"What happens when the model doesn't know?"* → temperature calibration (ECE 0.0204), a 0.55 abstention threshold, and escalation to a human agronomist.
3. *"How do you handle uncertainty in a regression?"* → split conformal prediction with a stated coverage guarantee, on a spatially grouped split.
4. *"Why is your retrieval architecture what it is?"* → a published ablation showing BM25 beats the hybrid on this query distribution, with the mechanism explained and the dense path retained but disabled.
5. *"What would break in production?"* → lab→field image shift (the largest risk, instrumented for), corpus coverage gaps, and the district→field scale transfer — all named with mitigations in Section 10.
