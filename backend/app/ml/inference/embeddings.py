"""Dense encoders for the RAG advisor.

Two implementations, selected automatically:

1. **SentenceTransformers** (preferred) - a multilingual sentence encoder such
   as `paraphrase-multilingual-MiniLM-L12-v2`. Best quality, but it needs a
   ~470 MB model download at first use.

2. **Latent Semantic Analysis** (fallback, always available) - TF-IDF over the
   corpus followed by a truncated SVD. This produces genuinely *dense* vectors
   whose cosine similarity reflects topical similarity, not just token
   overlap, and it needs no download and no GPU.

The LSA encoder is fitted on the corpus itself, which makes it reproducible and
makes the whole retrieval stack testable in CI with zero external artefacts.
"""
from __future__ import annotations

import logging
import pickle
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


class LSAEncoder:
    """TF-IDF + truncated SVD (latent semantic indexing)."""

    def __init__(self, n_components: int = 256, max_features: int = 20000, seed: int = 42,
                 n_iter: int = 4, n_oversamples: int = 2):
        self.n_components = n_components
        self.max_features = max_features
        self.seed = seed
        # `TruncatedSVD` densifies a (n_features x n_components) block during
        # the randomised range finder. At 60k features x 256 components that
        # block is ~1.4 GB, which OOM-kills a 2 GB CI runner. 20k features with
        # 4 power iterations peaks at ~350 MB and keeps ~51% of the variance.
        self.n_iter = n_iter
        self.n_oversamples = n_oversamples
        self.vectorizer = None
        self.svd = None
        self._fitted = False

    def fit(self, texts: list[str]) -> LSAEncoder:
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=2,
            stop_words="english",
        )
        X = self.vectorizer.fit_transform(texts)
        n_components = int(min(self.n_components, max(2, min(X.shape) - 1)))
        self.svd = TruncatedSVD(
            n_components=n_components,
            random_state=self.seed,
            algorithm="randomized",
            n_iter=self.n_iter,
            n_oversamples=self.n_oversamples,
        )
        self.svd.fit(X)
        self._fitted = True
        log.info("LSA encoder fitted: %d docs -> %d dims (explained variance %.3f)",
                 X.shape[0], n_components, float(self.svd.explained_variance_ratio_.sum()))
        return self

    @property
    def dim(self) -> int:
        return int(self.svd.n_components) if self.svd is not None else 256

    def encode(self, texts: list[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("LSAEncoder.fit() must be called before encode()")
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        X = self.vectorizer.transform(texts)
        V = self.svd.transform(X).astype(np.float32)
        norms = np.linalg.norm(V, axis=1, keepdims=True)
        return V / np.where(norms == 0, 1.0, norms)

    def save(self, path: str | Path) -> None:
        """Persist the encoder.

        The SVD components are stored as float32: they are 256 x n_features and
        the float64 copy doubles the artefact (41 MB -> 20 MB) for no measurable
        difference in retrieval quality.
        """
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        payload = {"vectorizer": self.vectorizer, "svd": self.svd}
        import contextlib

        with contextlib.suppress(Exception):  # pragma: no cover - defensive
            payload["svd"].components_ = payload["svd"].components_.astype("float32")
        with open(path, "wb") as fh:
            pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: str | Path) -> LSAEncoder:
        enc = cls()
        with open(path, "rb") as fh:
            state = pickle.load(fh)
        enc.vectorizer = state["vectorizer"]
        enc.svd = state["svd"]
        enc._fitted = True
        return enc

    @classmethod
    def fit_from_corpus(cls, corpus_path: str | Path, n_components: int = 256) -> LSAEncoder:
        """Refit the encoder from the crawled corpus.

        The encoder is a deterministic function of the corpus (fixed seed), so
        it can always be rebuilt instead of shipping a 20 MB binary artefact.
        """
        import json

        enc = cls(n_components=n_components)
        texts: list[str] = []
        for line in Path(corpus_path).read_text().splitlines():
            if not line.strip():
                continue
            doc = json.loads(line)
            texts.append(f"{doc['title']}. {doc['text']}")
        return enc.fit(texts)


class SentenceTransformerEncoder:
    """Wrapper around a sentence-transformers model (optional)."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None

    def _ensure(self) -> None:
        if self._model is None:
            import torch
            from sentence_transformers import SentenceTransformer

            # One thread: BLAS thread arenas cost real memory, and the model
            # is tiny - the win from more threads is negligible.
            torch.set_num_threads(1)
            self._model = SentenceTransformer(self.model_name)
            log.info("dense encoder loaded: %s (dim=%s)", self.model_name, self.dim)

    def _model_dim(self) -> int:
        getter = getattr(self._model, "get_embedding_dimension", None) or \
            getattr(self._model, "get_sentence_embedding_dimension", None)
        return int(getter()) if getter else 384

    @property
    def dim(self) -> int:
        self._ensure()
        return self._model_dim()

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode in bounded batches.

        Encoding 2,871 chunks in one call materialises the full activation
        tensor, which OOM-killed a 2 GB box. We chunk the input and use a
        small batch size so the peak activation memory stays bounded.
        """
        self._ensure()
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        import torch

        out: list[np.ndarray] = []
        with torch.inference_mode():
            for i in range(0, len(texts), 64):
                block = texts[i: i + 64]
                emb = self._model.encode(
                    block,
                    batch_size=8,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )
                out.append(np.asarray(emb, dtype=np.float32))
        return np.concatenate(out, axis=0) if out else np.zeros((0, self.dim), dtype=np.float32)

    def save(self, path: str | Path) -> None:  # pragma: no cover - not persisted
        return None


def build_encoder(texts: list[str], model_name: str | None = None, prefer_st: bool = True):
    """Return (encoder, kind). Falls back to LSA if sentence-transformers is absent."""
    if prefer_st and model_name:
        try:
            enc = SentenceTransformerEncoder(model_name)
            enc._ensure()
            return enc, "sentence-transformers"
        except Exception as exc:
            log.warning("sentence-transformers unavailable (%s); using LSA encoder", exc)
    return LSAEncoder().fit(texts), "lsa"
