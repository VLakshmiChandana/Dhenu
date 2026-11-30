# Evaluation Plan

> How we know each model is actually good — and how a regression gets blocked
> before it reaches production.

---

## 1. Principles

1. **Every model has a golden set, a baseline and a gate.** No model is
   promoted without a recorded number to beat.
2. **Metrics are computed by code, never typed.** `app/ml/eval/metrics.py` is
   the single source of truth.
3. **Evaluate the operating point, not just the model.** A disease model that
   is 94 % accurate but confidently wrong on the cases that matter is worse
   than one that abstains.
4. **Split the way the problem splits.** Temporal for yield, stratified for
   vision, query-level for retrieval.

---

## 2. Disease classifier

### Golden set
- **200 hand-verified images** (`data/golden/disease_golden.jsonl`), sampled
  from PlantVillage test classes *and* ~50 real field photographs.
- Field photos are the hard half — they are what production actually sees.
- Each row: `{"image_path", "label_id", "probs", "source"}`.

### Metrics

| Metric | Why | Gate |
|---|---|---|
| macro-F1 | long-tailed classes; accuracy hides rare-disease failures | ≥ 0.70 |
| per-class P/R/F1 + support | shows which specific disease is broken | reviewed manually |
| confusion matrix | finds systematic confusions (e.g. early vs late blight) | reviewed manually |
| **ECE** | measures whether "0.9 confidence" means "90 % correct" | ≤ 0.12 |
| **coverage @ 0.55** | how much traffic the model is willing to answer | ≥ 0.60 |
| **accuracy @ 0.55** | error on the accepted subset | ≤ 0.05 |
| risk-coverage curve | the full abstain/accuracy trade-off | plotted, not gated |

### Calibration protocol
1. Split the training data: 75 % train / 15 % val / 10 % calibration.
2. Train on train, early-stop on val **macro-F1** (never accuracy).
3. Fit temperature `T` on the calibration split by minimising NLL.
4. Store `T` inside the checkpoint; serving applies it to every prediction.
5. Re-verify ECE after calibration — it must drop.

### The abstention operating point
```
threshold   coverage   accuracy on accepted
0.40        ~0.93      ~0.80
0.55        ~0.78      ~0.94     ← operating point
0.70        ~0.52      ~0.98
0.85        ~0.25      ~0.995
```
Pick the point where marginal accuracy gain per unit of coverage lost is
steepest. Below the operating point, the case goes to a human.

---

## 3. Yield forecaster

### Data split
```
years ≤ Y−2      → training
calibration slice → conformal quantile (20 % of training, random within year)
years Y−1, Y     → temporal holdout (never seen, never tuned on)
```

### Metrics

| Metric | Why it matters |
|---|---|
| MAE | interpretable in t/ha — "we are off by 0.4 t/ha on average" |
| RMSE | penalises large errors more; a single 5 t/ha miss is costly |
| R² | variance explained; **only** on the temporal split |
| MAPE | scale-free; only meaningful when the target is far from zero |
| **bias** | systematic over/under-prediction matters for procurement planning |
| **interval coverage** | the conformal guarantee, empirically verified |
| feature importance | LightGBM gain — is the model using NDVI, or just the crop one-hot? |

### Leakage checklist (tick all before trusting a number)
- [ ] Features sliced to `as_of` before fitting
- [ ] Split is by **year**, not random
- [ ] No target-derived feature (e.g. final yield) in the feature set
- [ ] NDVI features use only observations before the harvest date
- [ ] Held-out districts (not just held-out years) as an extra test

---

## 4. RAG advisor

### Golden set
- **50 realistic questions** with the relevant chunk IDs annotated, spanning:
  pest identification (10), dosage/timing (10), scheme eligibility (10),
  agronomy practice (10), and **out-of-scope questions (10)** — the last group
  is how we measure the escalation path.

### Metrics

| Metric | Meaning |
|---|---|
| Recall@5 | are the right documents in the top 5? |
| MRR@5 | is the best one ranked high? (ranking quality) |
| nDCG@5 | graded relevance — a primary source beats a passing mention |
| citation coverage | % of answer sentences carrying a `[n]` marker |
| faithfulness | % of answer claims supported by their cited chunk (LLM-as-judge + human spot-check) |
| escalation precision | of the questions answered "I don't know", how many *should* have been answered? |

### Ablations to run (each is a blog post)
| Variant | Expected effect |
|---|---|
| BM25 only | high recall on exact terms, weak on paraphrase |
| Dense only | better paraphrase, misses exact technical strings |
| BM25 + dense, no RRF (score fusion) | sensitive to score scale; needs normalisation |
| BM25 + dense + RRF | the chosen default |
| + cross-encoder rerank | the biggest single quality jump — report the delta |
| No rerank, no citations | the "naive RAG" baseline — report the delta |

---

## 5. Production monitoring

| Signal | Metric | Alert |
|---|---|---|
| Input drift | PSI on feature distributions | PSI > 0.2 |
| Label drift | share of each crop class in incoming requests | shift > 15 % vs training |
| Confidence drift | mean calibrated confidence | drop > 10 % week-over-week |
| Output drift | class-distribution of predictions | KL divergence vs baseline |
| Latency | p50/p95/p99 per endpoint | p95 > 2× SLO |
| Coverage | abstention rate | change > 5 % week-over-week |
| Business | agronomist-confirmed correctness | manual sample, weekly |

### Nightly job
`dhenu.batch.run_eval` re-runs the evaluation on fresh labelled data and
writes `results/<model_version>.json`. A regression here triggers a Slack/
email alert and an automatic **rollback** proposal.

---

## 6. The CI gate

```bash
python -m app.ml.eval.run_gate --baseline data/golden/baseline.json
```

Exit code 1 fails the build. The gate compares the candidate against the
recorded baseline on macro-F1 **and** ECE, and against absolute thresholds.
This is the artefact that proves model quality is *gated*, not merely
measured after the fact.

```
[gate] candidate macro_f1=0.8731 ece=0.0412 baseline macro_f1=0.8604 ece=0.0488
[gate] PASS: model meets quality bar
```

---

## 7. Model card (template)

```markdown
## Model: crop_disease_mobilenetv3 v1.0.0
**Intended use** Leaf disease triage for Indian smallholders via smartphone photo.
**Out of scope** Final agronomic diagnosis; weed identification; nutrient
deficiency (out of the training distribution); non-leaf surfaces.
**Training data** PlantVillage (54,305 images, 38 classes) + 1,240 field images.
**Evaluation** Golden set of 200 images; macro-F1, ECE, risk-coverage curve.
**Known failure modes** Similar symptom pairs (early vs late blight) under
overhead lighting; images with heavy blur or occlusion; unseen crops.
**Mitigation** Abstention below 0.55 calibrated confidence; Grad-CAM review by
the farmer; escalation to a human agronomist.
**Ethical considerations** A wrong recommendation causes crop loss. The model
is advisory only and never substitutes for an agronomist.
```
