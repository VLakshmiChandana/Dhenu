/**
 * Mock-interview question bank.
 *
 * Every question is written the way it is actually asked in an ML / backend
 * interview: one correct answer, a "why" that a strong candidate can defend,
 * and the follow-up an interviewer will push with. The explanations are the
 * study material - reading them is worth more than memorising the letter.
 */

export type Category = "ML Fundamentals" | "Deep Learning" | "MLOps & Evaluation" | "Backend & System Design" | "Domain: Agriculture" | "Behavioural";

export interface InterviewQuestion {
  id: string;
  category: Category;
  difficulty: "Easy" | "Medium" | "Hard";
  question: string;
  options: string[];
  correct: number;
  explanation: string;
  followUp: string;
  concepts: string[];
}

export const INTERVIEW_QUESTIONS: InterviewQuestion[] = [
  {
    id: "q1",
    category: "ML Fundamentals",
    difficulty: "Easy",
    question:
      "You train a classifier on 35,000 leaf images across 38 classes and get 99% training accuracy but only 71% validation accuracy. What is the most likely cause and what do you do first?",
    options: [
      "The learning rate is too low - increase it 10x and retrain",
      "Overfitting: the model memorised the training set. Diagnose with train/val learning curves, then regularise (augmentation, weight decay, early stopping) and add data.",
      "The dataset is corrupt - delete and re-download it",
      "Use a deeper network so it can fit the training data even better",
    ],
    correct: 1,
    explanation:
      "A 28-point train/val gap is the textbook signature of overfitting. The first step is always to look at the two learning curves: if training loss keeps falling while validation loss rises after an epoch or two, you have memorisation. Fixes in order of cost: data augmentation and more data (the biggest lever), then weight decay / dropout, then early stopping on a validation metric, then a smaller or better-regularised backbone. Raising the learning rate or adding depth makes memorisation worse.",
    followUp: "How would you decide whether to add dropout vs. more augmentation, and how would you know if you are just overfitting the validation set?",
    concepts: ["train/val gap", "learning curves", "regularisation", "early stopping"],
  },
  {
    id: "q2",
    category: "ML Fundamentals",
    difficulty: "Medium",
    question:
      "Your model outputs probabilities for 5 classes. For 90% of samples the top class is correct, but when it is wrong it is confidently wrong (top-1 probability ≈ 0.95). What single, post-hoc, parameter-free technique fixes this without retraining?",
    options: [
      "Retrain with class weights to rebalance the loss",
      "Threshold the softmax output at 0.5 and reject the rest",
      "Temperature scaling: fit a single scalar T on held-out data so the softmax becomes softmax(logits / T)",
      "Replace softmax with a distance-to-centroid classifier",
    ],
    correct: 2,
    explanation:
      "Temperature scaling divides the logits by a single learned scalar T before the softmax. T > 1 flattens the distribution (less confident), T < 1 sharpens it. You fit T by minimising NLL on a held-out calibration set - it is one parameter, so it cannot overfit meaningfully, and it does not change the arg-max ranking at all, so accuracy is untouched. It fixes exactly the 'confidently wrong' symptom. Class weights change the decision boundary (requires retraining and can hurt accuracy), and a fixed 0.5 threshold is meaningless for 5 mutually exclusive classes.",
    followUp:
      "Why must the calibration set be separate from both training and the final test set, and how would you report the resulting reliability diagram?",
    concepts: ["temperature scaling", "calibration", "NLL", "ECE"],
  },
  {
    id: "q3",
    category: "ML Fundamentals",
    difficulty: "Medium",
    question:
      "You need 85% of predictions to be inside a 90% interval. You have 500 held-out residuals. What is the simplest method that gives a finite-sample guarantee, and what does the guarantee require?",
    options: [
      "Fit a Gaussian to the residuals and take the 90th percentile",
      "Split conformal prediction: take the 90th percentile of absolute residuals on a calibration set, and the guarantee holds marginally over exchangeable data",
      "Bootstrap the training set 1000 times and take the 90th percentile of the bootstrap means",
      "Use the model's own dropout variance as the interval width",
    ],
    correct: 1,
    explanation:
      "Split conformal is the workhorse: fit the model on the training set, compute absolute residuals on an untouched calibration set, and take the empirical (1-alpha) quantile with the finite-sample correction ceil((n+1)(1-alpha))/n. The guarantee is marginal: P(Y in C(X)) >= 1 - alpha, assuming exchangeability between calibration and test data - not a guarantee for each individual point, and not conditional on the feature values. Gaussian assumptions fail for heavy-tailed agriculture residuals; bootstrapping gives no finite-sample guarantee; MC-dropout variance is a different uncertainty concept entirely.",
    followUp:
      "What breaks the exchangeability assumption in production, and how would you detect that your intervals are under-covering in the field?",
    concepts: ["conformal prediction", "coverage guarantee", "exchangeability", "quantile"],
  },
  {
    id: "q4",
    category: "Deep Learning",
    difficulty: "Medium",
    question:
      "Why do you use Test-Time Augmentation (TTA) for leaf disease classification, and what is the cost?",
    options: [
      "It trains the model better - TTA adds training samples",
      "It averages predictions over several deterministic transforms of the same image, reducing variance and improving accuracy a little; it costs N forward passes at inference and can blur spatial cues if transforms are too aggressive",
      "It replaces the need for a calibration set",
      "It is a data augmentation technique applied only during training",
    ],
    correct: 1,
    explanation:
      "TTA averages the softmax over K transformed copies (flips, small rotations, slight scales) at inference. It reduces prediction variance from the model being sensitive to one particular crop of the leaf, typically worth 0.5-2 points of macro-F1 for a single-leaf classifier. The costs are Kx inference latency and the risk that aggressive transforms move the leaf out of its natural orientation - which is exactly the discriminative signal for some diseases. TTA must be applied identically at calibration time, otherwise the calibrated temperature is wrong.",
    followUp: "How many TTA variants did you use, what was the measured accuracy gain on your golden set, and how did it interact with your calibration set?",
    concepts: ["TTA", "variance reduction", "inference cost", "consistency with calibration"],
  },
  {
    id: "q5",
    category: "Deep Learning",
    difficulty: "Hard",
    question:
      "A Grad-CAM heatmap for 'Early blight' lights up the image border, not the lesion. What does that tell you and what do you do?",
    options: [
      "Grad-CAM is broken - discard it and remove the feature",
      "The model is using a spurious background cue (soil colour, pot edge, lighting) instead of the lesion; verify against a Grad-CAM++ / occlusion map and, if confirmed, fix it with background augmentation, cropping to the leaf, or tighter bounding boxes - Grad-CAM is a debugging tool, not a proof of causality",
      "The temperature is too high - lower it",
      "The image is too large - resize it",
    ],
    correct: 1,
    explanation:
      "Grad-CAM highlights the regions that most contributed to the chosen class. If the hot region is the border, the model is keying on background context - a classic shortcut (PotatoVillage images are shot on uniform backgrounds and a uniform lab background is itself predictive). Grad-CAM is only a coarse attribution, so cross-check with occlusion sensitivity or a perturbation test before concluding. The fix is at the data level: random backgrounds, random crops, or an explicit leaf-segmentation step. This is also why the golden set should be stratified and why you want field images from a different distribution in the evaluation.",
    followUp:
      "How would you test whether the classifier would still work on a photo taken in an open field rather than a lab?",
    concepts: ["Grad-CAM", "shortcut learning", "spurious features", "distribution shift"],
  },
  {
    id: "q6",
    category: "MLOps & Evaluation",
    difficulty: "Medium",
    question:
      "What does it mean to 'gate' a model in CI, and why gate on a golden set rather than the validation set you used for early stopping?",
    options: [
      "It means the CI job blocks the merge unless the model beats a threshold on a fixed, human-curated golden set that the model never trained on",
      "It means the model is converted to ONNX",
      "It means the model passes a unit test on a single example",
      "It means the training job exits with code 0",
    ],
    correct: 0,
    explanation:
      "A gate is a quality contract: 'merge only if macro-F1 >= X and ECE <= Y on the golden set'. The golden set must be a frozen, curated subset (for PlantVillage we hold out 25 images per class, 950 total, that are excluded from train/val/calib) so the metric does not drift every time you retrain. A validation set used for early stopping is optimistically biased - you implicitly selected the checkpoint that best fit it, so it overestimates quality. A frozen golden set gives a comparable number across commits, which is what makes it useful as a regression test.",
    followUp:
      "How would you prevent the golden set from slowly overfitting as engineers iterate against the CI gate?",
    concepts: ["model gate", "golden set", "regression test", "leakage"],
  },
  {
    id: "q7",
    category: "MLOps & Evaluation",
    difficulty: "Hard",
    question:
      "Your disease classifier gets 95% accuracy on the golden set but in production complaints show it never fires on real farmer photos. List the first four things you would check.",
    options: [
      "Increase the number of epochs; lower the learning rate; add more dropout; use a bigger backbone",
      "Input-distribution shift (lab vs field images), preprocessing mismatch between training and serving, class-prior shift (a disease that is rare in the field may never appear in a balanced dataset), and a broken inference path (different resize/colour/normalisation or a stale model artefact)",
      "Switch to a larger batch size; enable mixed precision; use cosine LR schedule; add label smoothing",
      "Add more GPUs; shard the dataset; use DDP; tune dataloader workers",
    ],
    correct: 1,
    explanation:
      "Balanced lab data tells you nothing about the field distribution. The systematic checks are: (1) distribution shift - is the production image pipeline identical to the training pipeline, and does it handle field photos (different lighting, backgrounds, resolution, blur)? (2) preprocessing parity - resize method, colour space, mean/std, and channel order must be byte-identical between the dataset loader and the serving path; (3) prior shift - a balanced 38-class set has no disease that is rare in reality, so you need per-class priors, abstention, and real field evaluation data; (4) artefact integrity - is the ONNX/checkpoint actually the version you think, and are the class label indices aligned with the registry metadata?",
    followUp:
      "How would you build a field-validation set cheaply, given you have almost no labelled field images?",
    concepts: ["distribution shift", "skew", "preprocessing parity", "class prior"],
  },
  {
    id: "q8",
    category: "MLOps & Evaluation",
    difficulty: "Medium",
    question:
      "You need to serve a MobileNetV3 model in a FastAPI container with no GPU and a 2 GB RAM limit. What is the production-oriented serving choice and why?",
    options: [
      "Keep PyTorch and load the model per request - simplest",
      "Export to ONNX and run it with an ONNX Runtime session created once at startup, with the session shared across requests (ONNX Runtime is thread-safe for inference); optionally quantise to int8 for memory and speed",
      "Run it in a subprocess per request for isolation",
      "Convert to a pickle and load it with joblib in every worker",
    ],
    correct: 1,
    explanation:
      "Exporting to ONNX gives a portable, framework-free artefact with fast CPU inference and a much smaller resident memory footprint than the PyTorch runtime (int8 dynamic quantisation typically cuts MobileNetV3 size several-fold). Create the InferenceSession once at application startup and share it - sessions are safe for concurrent Run() calls. Model-per-request loading is the classic production bug: it multiplies latency and memory by request volume. TorchScript is an acceptable fallback, and a quantised ONNX int8 model on CPU is often 2-3x faster than eager PyTorch.",
    followUp:
      "How would you verify the ONNX output matches the PyTorch output, and what tolerance would you accept?",
    concepts: ["ONNX", "ONNX Runtime", "quantisation", "model lifecycle"],
  },
  {
    id: "q9",
    category: "MLOps & Evaluation",
    difficulty: "Medium",
    question:
      "How do you decide to promote a model from staging to production, and how do you roll it back?",
    options: [
      "Promote whenever validation accuracy improves; roll back by redeploying the previous git commit",
      "Promote on the golden-set gate (macro-F1 and ECE thresholds) plus a shadow/canary period with live traffic, recording the artefact hash in the model registry; roll back by pointing the registry alias back to the previous version, which requires zero rebuild",
      "Promote if the model is smaller; roll back by keeping a copy of the checkpoint in /tmp",
      "Promote manually whenever a senior engineer approves; roll back by deleting the database row",
    ],
    correct: 1,
    explanation:
      "A promotion policy should be declarative and auditable: the registry stores version, artefact hash, metrics, training-data fingerprint and status (staging -> canary -> production). Canary/shadow traffic lets you compare live behaviour against the incumbent before full rollout. Rollback must be a pointer flip - an alias in the registry - not a rebuild, so it takes seconds. The registry also gives you the artefact hash, which is what makes 'which exact weights produced this prediction?' answerable months later.",
    followUp:
      "What drift signals would make you roll back automatically rather than on human judgement?",
    concepts: ["model registry", "canary", "shadow traffic", "rollback"],
  },
  {
    id: "q10",
    category: "Backend & System Design",
    difficulty: "Easy",
    question:
      "A farmer uploads the same leaf photo twice. The second upload took 1.4 seconds of CPU inference. How do you avoid paying for it twice?",
    options: [
      "Add a loading spinner",
      "Hash the file bytes (SHA-256) and use it as a cache key in Redis with a TTL, so a repeated upload returns the stored prediction",
      "Store the image on the local disk and check for duplicates with os.listdir",
      "Ask the farmer not to upload twice",
    ],
    correct: 1,
    explanation:
      "Content-addressed caching: SHA-256 the raw bytes (not the filename), look up a Redis key like pred:sha256:<digest>, and on hit return the stored prediction + Grad-CAM URL instantly. This is idempotent ingestion - a repeated input is a free cache hit. Include the model version in the key (pred:<model_version>:sha256:<digest>) so a new model version does not serve stale predictions from an old model. A TTL keeps the cache bounded, and the cache should degrade gracefully if Redis is down (miss -> compute).",
    followUp:
      "Where do you put the key, what TTL do you use, and what happens when Redis is unavailable?",
    concepts: ["content-addressed cache", "idempotency", "cache invalidation", "TTL"],
  },
  {
    id: "q11",
    category: "Backend & System Design",
    difficulty: "Medium",
    question:
      "Why run the Sentinel-2 NDVI job as a Celery beat task instead of on every page load?",
    options: [
      "Celery is faster than FastAPI",
      "Because reading and reprojecting Sentinel-2 JP2 scenes is slow and I/O bound; schedule it on a beat (daily) so results are computed once, cached, and served from the database, instead of every request paying the cost and hammering the AWS open-data bucket",
      "Because FastAPI cannot do file I/O",
      "To avoid needing a database",
    ],
    correct: 1,
    explanation:
      "Compute once, serve many. A single NDVI observation for a field requires listing objects on S3, opening JP2 scenes, reading windows, reprojecting with pyproj and masking clouds - seconds to minutes of work plus significant memory. Doing that inline would make the endpoint unusable and would violate the fair-use expectations of the open-data bucket. A daily beat task at an off-peak minute writes NdviPoint rows; the API reads them from Postgres and the frontend caches the series. The worker must be idempotent (upsert on (field_id, date)) so a retry does not duplicate rows.",
    followUp:
      "How would you handle a field whose tile has no cloud-free scene for three weeks?",
    concepts: ["Celery beat", "batch vs online", "idempotent upsert", "cost of remote I/O"],
  },
  {
    id: "q12",
    category: "Backend & System Design",
    difficulty: "Hard",
    question:
      "Design the read path for 'NDVI time series for my field for the last 6 months' so it stays fast for 10k concurrent users.",
    options: [
      "Query Sentinel-2 directly in the request",
      "Precompute per-field NDVI into Postgres (partitioned by date, indexed on field_id + date), serve from a read replica, cache hot series in Redis with a TTL, and return a pre-aggregated series; optionally add a time-series rollup table (daily -> weekly) for long ranges",
      "Load all rows into memory and sort in Python",
      "Return a static JSON file per field",
    ],
    correct: 1,
    explanation:
      "The online path must never touch remote satellite data. Precompute into Postgres with a composite index on (field_id, observed_at), read from a replica, and cache the serialised series in Redis because NDVI series are read far more often than they change. For long ranges, pre-aggregate to weekly rollups so the response size is bounded. For multi-tenant scale, Postgres partitioning by time and row-level security by tenant_id keep queries bounded. The frontend should also keep the series in a query cache (react-query) so navigation does not refetch.",
    followUp:
      "Where would you put the cache-aside read, and how do you invalidate it when a new scene is ingested?",
    concepts: ["cache-aside", "read replica", "indexing", "rollups"],
  },
  {
    id: "q13",
    category: "Backend & System Design",
    difficulty: "Medium",
    question:
      "Your RAG advisor must answer in Hindi, Kannada, Telugu and Tamil. What is the correct way to handle multilingual retrieval?",
    options: [
      "Translate the user question to English with a Google API call, then search the English corpus",
      "Build a multilingual dense encoder (e.g. paraphrase-multilingual-MiniLM) so queries and documents embed into a shared vector space, and keep a lexical BM25 index for the English/technical terms and exact disease or chemical names; always return source citations",
      "Use one English sentence-transformer and hope embeddings are language agnostic",
      "Build a separate index per language and pick one at random",
    ],
    correct: 1,
    explanation:
      "Sentence embeddings from an English-only model are not language agnostic - the vector spaces of an English encoder do not align for Kannada text. The correct stack is a multilingual dense encoder for semantic matching across languages, plus a lexical index for exact-match terms (chemical names, dosage numbers, product codes, 'Tridax', 'Mancozeb' - which farmers type verbatim). RRF (Reciprocal Rank Fusion) merges the two ranked lists without needing score calibration between them. Always cite the source document and URL, and refuse to answer rather than invent a dosage.",
    followUp:
      "How would you evaluate the multilingual retrieval quality, and what ground truth would you build?",
    concepts: ["multilingual embeddings", "BM25", "RRF", "grounded generation"],
  },
  {
    id: "q14",
    category: "Backend & System Design",
    difficulty: "Hard",
    question:
      "Explain Reciprocal Rank Fusion and why you would use it instead of averaging BM25 scores with cosine similarities.",
    options: [
      "RRF just adds the two scores",
      "RRF ranks each retriever independently and merges with 1/(k + rank), so it needs no score calibration between retrievers whose score scales are incompatible; k=60 damps the head of the list",
      "RRF is a training objective for dense encoders",
      "RRF removes the need for a lexical index",
    ],
    correct: 1,
    explanation:
      "BM25 scores are unbounded and query-dependent; cosine similarity is in [-1, 1]. Averaging them requires per-query normalisation that is unstable. RRF sidesteps this by using only ranks: fused(d) = sum over retrievers of w_r / (k + rank_r(d)). The constant k (60 by default) controls how much the top of the list dominates. It is trivial to implement, needs no training, and is robust when you later add a third retriever. The catch, which you must measure, is that on exact-term queries the lexical retriever dominates - so you tune the per-retriever weights on a golden query set and report the ablation.",
    followUp:
      "Your ablation shows BM25-only beats the hybrid. Do you ship the hybrid anyway? Explain the trade-off.",
    concepts: ["RRF", "rank fusion", "score calibration", "retrieval ablation"],
  },
  {
    id: "q15",
    category: "Backend & System Design",
    difficulty: "Medium",
    question:
      "How should the API behave when Redis, MinIO and the LLM provider are all down?",
    options: [
      "Return 500 for every request",
      "Degrade gracefully: Redis down -> skip the cache and compute; MinIO down -> fall back to local disk; no LLM -> use the extractive composer that answers straight from the retrieved passages; the core disease classifier and yield model keep working because they are local",
      "Retry forever with exponential backoff",
      "Disable the whole application",
    ],
    correct: 1,
    explanation:
      "Graceful degradation is a design decision, not an accident. Every external dependency is optional at runtime: cache-aside with a try/except, storage with a local-filesystem fallback, and an LLM client with a deterministic extractive fallback that quotes the retrieved passage. The local, cheap, deterministic components (the CNN classifier, LightGBM, the rule engine) stay up - those are the ones a farmer with no connectivity actually needs. Health checks should report degraded dependencies so the on-call engineer sees it, and every fallback path should be covered by a test with the dependency mocked out.",
    followUp:
      "Show me a test that proves the advisor still answers when the LLM client raises.",
    concepts: ["graceful degradation", "fallbacks", "dependency isolation", "health checks"],
  },
  {
    id: "q16",
    category: "Backend & System Design",
    difficulty: "Medium",
    question:
      "What is the difference between a JWT the user holds and a refresh token, and what should you store server-side?",
    options: [
      "There is no difference",
      "A short-lived access JWT (minutes) is held by the client and sent as a bearer token; a long-lived refresh token is stored server-side (hashed) and rotated on use. Revoking the refresh token kills all sessions for that user - which is why the server keeps a hashed copy rather than trusting the client",
      "Both should be stored in localStorage",
      "Refresh tokens should be longer-lived than access tokens so the user logs in less",
    ],
    correct: 1,
    explanation:
      "Access tokens are cheap to verify statelessly (signature check, no DB hit) but cannot be revoked before expiry - so keep the TTL short (15 minutes or less). Refresh tokens are the revocable half: store only a hash of them with a device/session record, rotate on every use, and detect reuse of an already-rotated token as a compromise signal. Store them in an httpOnly, Secure, SameSite cookie rather than localStorage, where any XSS can read them. Hash the password with Argon2id, never MD5 or plain SHA.",
    followUp: "How do you invalidate all sessions for a farmer who lost their phone?",
    concepts: ["JWT", "refresh rotation", "revocation", "Argon2id"],
  },
  {
    id: "q17",
    category: "Domain: Agriculture",
    difficulty: "Medium",
    question:
      "Why is NDVI useful for a farmer, and what are two situations where NDVI is misleading?",
    options: [
      "NDVI measures the total biomass a farmer will harvest",
      "NDVI measures greenness/photosynthetic vigour and works well for canopy density and early stress detection; it saturates on dense canopies and is unreliable for very sparse seedlings, and dense non-crop vegetation (weeds, neighbouring plots, tree canopy) inflates the signal for a small plot",
      "NDVI is only valid for rice",
      "NDVI requires the farmer to own a drone",
    ],
    correct: 1,
    explanation:
      "NDVI = (NIR - Red) / (NIR + Red) and correlates well with canopy greenness and vigour, which is why it is the backbone of crop monitoring. Two classic failure modes: (1) saturation - once canopy closure is reached, NDVI stops increasing, so it cannot distinguish good from excellent late-season canopy; (2) signal contamination - a field-edge pixel or a neighbouring crop with higher NDVI can dominate the field mean over a small plot. That is why you must mask clouds and use a field-boundary polygon, and why EVI (which reduces atmospheric and soil-background sensitivity) is computed alongside it.",
    followUp: "How would you reduce the field-edge contamination in your aggregation?",
    concepts: ["NDVI", "EVI", "saturation", "pixel aggregation"],
  },
  {
    id: "q18",
    category: "Domain: Agriculture",
    difficulty: "Hard",
    question:
      "A yield model is trained on district-level yields but must predict per-field. What is the most serious methodological problem, and what is the right fix?",
    options: [
      "District yields are too noisy to use",
      "Ecological fallacy / scale mismatch: relationships learned at district level do not transfer to field level, and district aggregates leak spatial autocorrelation. Fix with field-level training data (or explicitly hierarchical/area-weighted features), a spatial-aware split (hold out entire districts or blocks, never random rows), and per-field features such as the field's own NDVI series",
      "Use a deeper neural network",
      "Predict district yields and divide by area",
    ],
    correct: 1,
    explanation:
      "This is the classic ecological fallacy: the relationship between weather and yield at district level can be very different from the field-level relationship, and random row splits leak information because neighbouring fields share weather and soil. The fixes: train on field-level observations; hold out whole districts/blocks for evaluation so the test set is genuinely unseen geography; include field-scale signals (the field's own NDVI time series, soil sample, sowing date, irrigation); and, if only district data exists, use a hierarchical model with explicit partial pooling rather than pretending the fields are iid. Always report metrics on the spatially held-out split, not a random split.",
    followUp:
      "How would you validate that your spatial split is not leaking, and how do you report uncertainty for a single field?",
    concepts: ["ecological fallacy", "spatial autocorrelation", "grouped split", "hierarchical modelling"],
  },
  {
    id: "q19",
    category: "Domain: Agriculture",
    difficulty: "Medium",
    question:
      "What is PM-KISAN and why is a rule engine better than a trained classifier for scheme eligibility?",
    options: [
      "PM-KISAN gives ₹6,000 a year to landholding farmer families. Eligibility is a published, deterministic rule set (landholding criteria, category, exclusion lists, residency), so a rule engine with a JSON DSL is auditable and explainable, whereas a classifier would be an opaque approximation of rules you can simply read",
      "PM-KISAN is a crop insurance scheme run by insurance companies",
      "Because machine learning cannot be used in government schemes",
      "PM-KISAN pays based on the NDVI of the field",
    ],
    correct: 0,
    explanation:
      "PM-KISAN (Pradhan Mantri Kisan Samman Nidhi) provides ₹6,000 per year in three instalments to eligible landholding farmer families, with defined exclusion categories. Eligibility logic is rule-shaped, so a JSON DSL rule engine is the right tool: each rule has a predicate, a human-readable reason and a source citation, and a missing input is handled explicitly (ask for it) rather than guessed. A classifier trained on historical disbursements would be less accurate, unauditable, and legally indefensible. The engine should return, per scheme, the reasons matched, the reasons failed and the missing documents.",
    followUp:
      "How do you handle a farmer whose data is incomplete - do you reject, or ask for more?",
    concepts: ["PM-KISAN", "rule engine", "explainability", "missing data"],
  },
  {
    id: "q20",
    category: "Domain: Agriculture",
    difficulty: "Medium",
    question:
      "Why must a WhatsApp agronomy bot abstain or hand off to a human instead of always answering?",
    options: [
      "Because WhatsApp does not support images",
      "Because pesticide dosage advice is safety-critical: a wrong dosage can destroy a crop or harm the person applying it, regulations change, and the corpus is regional. So the bot must only state dosages that exist verbatim in the sourced document with a citation, and must abstain (and escalate to an agri officer) when confidence or coverage is low",
      "Because farmers prefer to talk to other farmers",
      "To reduce server costs",
    ],
    correct: 1,
    explanation:
      "Agronomy advice is safety-critical and time-varying - recommendations are crop-, stage-, region- and season-specific, and pesticide labels are legally binding. The correct design is a grounded, cited, abstaining bot: retrieval first, answer strictly from retrieved passages, always attach the source URL, refuse when the retrieval score is below threshold, and route to a human agronomist. The same reasoning drives the classifier's abstention threshold: when the top-1 probability is low, the honest output is 'I am not sure - a local officer will verify this', not a confident wrong answer. This is the single most important design decision in the whole project and a guaranteed interview topic.",
    followUp:
      "How do you measure the quality of the bot's answers, and how do you keep a human in the loop operationally?",
    concepts: ["abstention", "grounding", "citations", "human-in-the-loop"],
  },
  {
    id: "q21",
    category: "Behavioural",
    difficulty: "Easy",
    question: "Tell me about a time your model performed worse in production than in the notebook. What did you do?",
    options: [
      "I retrained until it matched the notebook numbers",
      "I treated it as a distribution-shift bug, not a tuning problem: I compared real inputs against training inputs, found the preprocessing and lighting mismatch, fixed the pipeline parity, added field photos to training, re-ran the golden gate and documented the incident. I also added an input-distribution check so the next shift is caught by a metric rather than a complaint",
      "I replaced the model with a rule-based system",
      "I shipped the notebook version anyway because the offline metrics were better",
    ],
    correct: 1,
    explanation:
      "Interviewers are testing your debugging method and intellectual honesty, not your luck. A strong answer: (1) reproduce the discrepancy with a failing example, (2) diff the inputs pipeline-by-pipeline, (3) form a hypothesis and test it cheaply, (4) fix at the root cause rather than patching the threshold, (5) add a regression test and a monitoring signal so it cannot recur silently. Mentioning that you added a distribution-shift metric turns a failure into an engineering improvement - and it matches exactly what the golden-set gate does in your project.",
    followUp: "How did you prove the fix generalised rather than just fitting the one bug you found?",
    concepts: ["debugging method", "distribution shift", "root cause", "regression test"],
  },
  {
    id: "q22",
    category: "Behavioural",
    difficulty: "Medium",
    question: "Why did you choose this project, and what would you build next given three more months?",
    options: [
      "Because the topic sounded impressive for a resume",
      "Because crop disease and yield loss in India is a real, measurable problem and the interesting engineering is the combination: a vision model that must abstain, a forecasting model with honest intervals, satellite time series, and grounded multilingual retrieval, all under a reproducible pipeline. Next: real field data from partner farms, a Hindi-first speech interface for low-literacy users, and an on-device int8 model for feature phones",
      "Because the dataset was the easiest one to download",
      "Because it uses the most deep learning",
    ],
    correct: 1,
    explanation:
      "The question is what you think the problem is and how you prioritise. Strong answers connect the technical choices to a user and a constraint: farmers are often low-literacy, on patchy connectivity, on cheap Android phones - which is why the product has a WhatsApp/voice interface, a PWA that works offline, and a small quantised model. A concrete next step shows you know the gap between a demo and a deployed system (real field data is the real bottleneck; no amount of modelling fixes it). Naming the constraint you would attack first is more convincing than listing more features.",
    followUp: "If you could only add one dataset in the next month, which one and why?",
    concepts: ["motivation", "prioritisation", "user constraints", "roadmap"],
  },
  {
    id: "q23",
    category: "ML Fundamentals",
    difficulty: "Hard",
    question:
      "You have 38 classes with severe imbalance (some classes 40x smaller than others). You use weighted cross-entropy. What are the two failure modes of naive inverse-frequency weighting, and what is better?",
    options: [
      "Inverse-frequency weighting over-boosts rare classes, so the model predicts them at the expense of common classes and the overall accuracy drops; and the effective class weights become very large, making the loss high-variance and unstable. Better: class-balanced sampling plus label smoothing, or focal loss (gamma ~ 2) which down-weights easy examples, and evaluate with macro-F1 rather than accuracy",
      "Inverse-frequency weighting always improves macro-F1 and never hurts accuracy",
      "The failure mode is that the weights must be floats",
      "Use no weighting at all - just train longer",
    ],
    correct: 0,
    explanation:
      "Inverse-frequency weights have two failure modes. First, effective number of samples: extreme weights let a handful of rare examples dominate gradients, so the classifier trades overall accuracy for minority recall - and because the evaluation metric usually matters for the common crops, this is a bad trade. Second, with weight ratios of 40x the loss becomes high-variance and training destabilises. Better approaches: class-balanced oversampling (repeat rare images) combined with class-balanced loss, or focal loss which reduces the weight of already-easy examples so the gradient focuses on hard ones. And evaluate with macro-F1 / per-class recall - accuracy hides exactly this failure.",
    followUp:
      "How would you pick the focal-loss gamma, and how would you confirm the rare-class recall actually improved without wrecking the common classes?",
    concepts: ["class imbalance", "focal loss", "label smoothing", "macro-F1"],
  },
  {
    id: "q24",
    category: "MLOps & Evaluation",
    difficulty: "Hard",
    question:
      "Define Expected Calibration Error, and describe what a reliability diagram looks like for an over-confident model.",
    options: [
      "ECE = mean absolute difference between confidence and accuracy, binned by confidence. For an over-confident model the reliability curve lies above the diagonal (predicted confidence exceeds observed accuracy), with high-confidence bins showing the largest gap",
      "ECE is the mean cross-entropy loss",
      "ECE measures how many predictions are wrong",
      "ECE is always zero for a well-trained model",
    ],
    correct: 0,
    explanation:
      "ECE = sum_b (n_b/N) * |acc(B_b) - conf(B_b)| over confidence bins. A perfectly calibrated model has accuracy equal to confidence in every bin, so the curve lies on the diagonal and ECE ~ 0. An over-confident model sits above the diagonal: it claims 0.95 and is right ~0.7 of the time. Temperature scaling fixes this by flattening the softmax, which moves the curve onto the diagonal without changing which class wins. Report ECE together with a reliability diagram and a Brier score - ECE is bin-sensitive, so also check per-class calibration, since a model can be well calibrated overall while one rare disease is wildly over-confident.",
    followUp: "Why is ECE sensitive to the number of bins, and what would you report if it disagreed with the Brier score?",
    concepts: ["ECE", "reliability diagram", "Brier score", "over-confidence"],
  },
  {
    id: "q25",
    category: "Backend & System Design",
    difficulty: "Medium",
    question:
      "A WhatsApp bot receives a photo, classifies it, and answers. Why is the flow 'webhook -> 200 OK -> queue -> worker' rather than 'webhook -> do the work -> 200 OK'?",
    options: [
      "Because WhatsApp requires a fast reply",
      "Because Twilio (and most webhook providers) time out and retry after a few seconds; an image upload plus CNN inference plus retrieval can exceed that, which causes duplicate processing. You acknowledge immediately with 200, enqueue the job, and let the worker do the work and send the reply asynchronously through the WhatsApp send API",
      "Because HTTP cannot do work",
      "To make the code shorter",
    ],
    correct: 1,
    explanation:
      "Webhook providers enforce a timeout (often ~10-15 s) and retry on non-2xx, so doing inference inline causes duplicate processing and duplicate billings. The standard pattern is: verify the signature, persist the inbound message, enqueue, return 200 fast; a worker performs the classification and retrieval and then sends the reply through the provider's outbound API. You must also make the handler idempotent (dedupe on the provider's message SID) because providers retry even after a 200 if the response is slow, and you must return a TwiML response within the timeout for the voice path.",
    followUp: "How do you make the handler idempotent and how do you handle the voice path, where you must return TwiML inline?",
    concepts: ["webhook semantics", "idempotency", "async workers", "TwiML"],
  },
  {
    id: "q26",
    category: "Domain: Agriculture",
    difficulty: "Medium",
    question:
      "What is a Golden set in this project and how do you build one that does not leak?",
    options: [
      "The golden set is the training set - it is the data the model learns from",
      "A frozen, human-verified subset of images/queries excluded from train, val and calibration, used as the CI quality gate and the final unbiased report. To avoid leakage: split by source folder first so no near-duplicate image of the same leaf lands in two splits, verify zero filename/hash overlap, and keep the golden set under version control and frozen so the metric is comparable across runs",
      "A dataset of the highest-confidence training images",
      "A second training run with a different seed",
    ],
    correct: 1,
    explanation:
      "A golden set is the project's contract for 'did this change make the model better or worse?'. Build it by: (1) splitting at the source level before selecting anything, so near-duplicates (PlantVillage has multiple shots of the same leaf) never straddle splits; (2) verifying zero hash/filename overlap between golden and train/val; (3) curating a balanced number per class (25/class here = 950 images) so macro-F1 is not dominated by frequent classes; (4) freezing it in version control; and (5) never training on it or using it for early stopping or calibration. Report the golden metrics as the headline number and keep the validation set for model selection only.",
    followUp: "How would you add new field photos to the golden set later without invalidating the historical metric?",
    concepts: ["golden set", "data leakage", "grouped split", "regression gate"],
  },
];

export const INTERVIEW_CATEGORIES: Category[] = [
  "ML Fundamentals",
  "Deep Learning",
  "MLOps & Evaluation",
  "Backend & System Design",
  "Domain: Agriculture",
  "Behavioural",
];
