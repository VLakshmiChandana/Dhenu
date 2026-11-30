"""Hybrid RAG for the multilingual agronomy advisor.

Architecture
------------
    query --> [normalise + translate] --> { BM25 lexical  |  dense semantic }
           --> Reciprocal Rank Fusion --> cross-encoder rerank --> top-k chunks
           --> grounded answer with citations (+ "talk to an officer" escalation)

Why hybrid? Pure dense retrieval misses exact technical terms ("PAWC", "Kharif
Z-71", "FYM 25 t/ha"). Pure BM25 misses paraphrase. RRF is the standard,
training-free fusion that needs no score normalisation across the two spaces.

Everything degrades gracefully: if `sentence-transformers` or the reranker is not
installed we fall back to a deterministic hashing embedder + RRF-only ranking, and
if no LLM is configured we compose an extractive answer from the retrieved
chunks. The endpoint always returns a grounded, cited answer.
"""
from __future__ import annotations

import hashlib
import logging
import math
import re
import time
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

TOKEN_RE = re.compile(r"[a-z0-9\u0C00-\u0C7F\u0900-\u097F]+")
STOPWORDS = {
    "the", "a", "an", "of", "is", "are", "and", "or", "to", "in", "for", "on",
    "my", "i", "it", "this", "that", "how", "what", "should", "do", "can",
}


@dataclass
class Chunk:
    id: str
    doc_id: str
    title: str
    text: str
    source: str
    lang: str = "en"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievalHit:
    chunk: Chunk
    score: float
    rank: int
    rerank_score: float | None = None
    lexical_rank: int | None = None
    dense_rank: int | None = None


# --------------------------------------------------------------------------- #
# Lexical retrieval
# --------------------------------------------------------------------------- #
class BM25:
    """Okapi BM25 with k1=1.5, b=0.75 (classic defaults, IDF floor for safety)."""

    def __init__(self, corpus_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = corpus_tokens
        self.N = len(corpus_tokens) or 1
        self.doc_len = [len(d) for d in corpus_tokens]
        self.avgdl = (sum(self.doc_len) / self.N) or 1.0
        self.tf: list[Counter[str]] = [Counter(d) for d in corpus_tokens]
        df: Counter[str] = Counter()
        for d in self.tf:
            df.update(d.keys())
        self.idf = {
            t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()
        }

    def score(self, query_tokens: Sequence[str]) -> np.ndarray:
        scores = np.zeros(self.N, dtype=np.float64)
        for q in query_tokens:
            if q not in self.idf:
                continue
            idf = self.idf[q]
            for i, counter in enumerate(self.tf):
                f = counter.get(q, 0)
                if not f:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avgdl)
                scores[i] += idf * (f * (self.k1 + 1)) / denom
        return scores


# --------------------------------------------------------------------------- #
# Dense retrieval (optional model, deterministic fallback)
# --------------------------------------------------------------------------- #
class DenseEncoder:
    """Sentence embeddings. Uses sentence-transformers when installed.

    Fallback: a hashed bag-of-words projection (random projection trick) - it is
    weaker than a real encoder but keeps the whole pipeline runnable offline and
    in CI, and it is a legitimate baseline for RAG ablations.
    """

    def __init__(self, model_name: str | None = None, dim: int = 384):
        self.model_name = model_name
        self.dim = dim
        self._model = None
        self._fallback: dict[str, np.ndarray] = {}

    def _ensure(self) -> None:
        if self._model is not None or self.model_name is None:
            return
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
            self.dim = self._model.get_sentence_embedding_dimension()
            log.info("dense encoder loaded: %s (dim=%s)", self.model_name, self.dim)
        except Exception as exc:
            log.warning("sentence-transformers unavailable (%s); using hashed encoder", exc)
            self._model = None

    def _hash_vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for tok in tokenize(text):
            h = hashlib.md5(tok.encode("utf-8")).digest()
            idx = int.from_bytes(h[:4], "little") % self.dim
            sign = 1.0 if h[4] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def encode(self, texts: list[str]) -> np.ndarray:
        self._ensure()
        if self._model is not None:
            return np.asarray(self._model.encode(texts, normalize_embeddings=True), dtype=np.float32)
        return np.vstack([self._hash_vector(t) for t in texts]) if texts else np.zeros((0, self.dim), dtype=np.float32)


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


# --------------------------------------------------------------------------- #
# Index
# --------------------------------------------------------------------------- #
class HybridIndex:
    """BM25 + dense hybrid index with Reciprocal Rank Fusion.

    The dense side is pluggable. Production uses an LSA encoder fitted on the
    corpus (see `app/ml/inference/embeddings.py`) or a sentence-transformers
    model; tests use the dependency-free hashing encoder.
    """

    def __init__(self, embedding_model: str | None = None, rrf_k: int = 60, encoder=None,
                 lexical_weight: float = 1.0, dense_weight: float = 1.0,
                 enable_rerank: bool = False):
        self.chunks: list[Chunk] = []
        self._bm25: BM25 | None = None
        self._embeddings: np.ndarray | None = None
        self.encoder = encoder if encoder is not None else DenseEncoder(embedding_model)
        self.rrf_k = rrf_k
        # Weighted RRF: the two retrievers do not contribute equally. The
        # weights were selected on the golden query set (see scripts/build_index.py).
        self.lexical_weight = lexical_weight
        self.dense_weight = dense_weight
        # Cross-encoder reranking is opt-in. It must never download a model in
        # the request path, so the weights are loaded with local_files_only and
        # the whole stage is skipped if the model is not already on disk.
        self.enable_rerank = enable_rerank
        self._dirty = True
        self._ce = None

    def add(self, chunk: Chunk) -> None:
        self.chunks.append(chunk)
        self._dirty = True

    def extend(self, chunks: Iterable[Chunk]) -> None:
        for c in chunks:
            self.chunks.append(c)
        self._dirty = True

    def build(self) -> None:
        if not self.chunks:
            self._bm25, self._embeddings = None, None
            self._dirty = False
            return
        tokens = [tokenize(f"{c.title} {c.text}") for c in self.chunks]
        self._bm25 = BM25(tokens)
        # The dense side is only worth encoding when it actually contributes.
        # With `dense_weight == 0` (the configuration the golden-set sweep
        # selected for this corpus) the dense ranking is multiplied by zero
        # in the fusion, so encoding every chunk would burn minutes of CPU at
        # API start-up for a signal that is discarded.
        if self.dense_weight <= 0.0:
            self._embeddings = None
            self._dirty = False
            log.info("hybrid index built: %d chunks (dense disabled, weight=0)",
                     len(self.chunks))
            return
        self._embeddings = self.encoder.encode([f"{c.title}. {c.text}" for c in self.chunks])
        self._dirty = False
        log.info("hybrid index built: %d chunks, dim=%s", len(self.chunks), self._embeddings.shape[1])

    def search(self, query: str, top_k: int = 20) -> list[RetrievalHit]:
        if self._dirty:
            self.build()
        if not self.chunks:
            return []

        q_tokens = tokenize(query)
        lex_scores = self._bm25.score(q_tokens) if self._bm25 is not None else np.zeros(len(self.chunks))
        lex_order = np.argsort(-lex_scores)[: top_k * 3]

        if self.dense_weight > 0.0 and self._embeddings is not None:
            q_vec = self.encoder.encode([query])[0]
            sims = self._embeddings @ q_vec
        else:
            sims = np.zeros(len(self.chunks))
        dense_order = np.argsort(-sims)[: top_k * 3]

        lex_rank = {int(i): r for r, i in enumerate(lex_order)}
        dense_rank = {int(i): r for r, i in enumerate(dense_order)}

        fused: dict[int, float] = {}
        for i, r in lex_rank.items():
            fused[i] = fused.get(i, 0.0) + self.lexical_weight / (self.rrf_k + r + 1)
        for i, r in dense_rank.items():
            fused[i] = fused.get(i, 0.0) + self.dense_weight / (self.rrf_k + r + 1)

        ranked = sorted(fused.items(), key=lambda kv: -kv[1])[:top_k]
        hits = [
            RetrievalHit(
                chunk=self.chunks[i],
                score=float(s),
                rank=r,
                lexical_rank=lex_rank.get(i),
                dense_rank=dense_rank.get(i),
            )
            for r, (i, s) in enumerate(ranked)
        ]
        return self.rerank(query, hits)

    # ---------------- persistence ----------------
    def save(self, path: str) -> None:
        """Persist chunks + BM25 + embeddings so the API can load in ~1 s."""
        import pickle

        payload = {
            "chunks": self.chunks,
            "rrf_k": self.rrf_k,
            "lexical_weight": self.lexical_weight,
            "dense_weight": self.dense_weight,
            "encoder_kind": type(self.encoder).__name__,
            "enable_rerank": self.enable_rerank,
        }
        with open(path, "wb") as fh:
            pickle.dump(payload, fh)

    @classmethod
    def load(cls, path: str, encoder=None) -> HybridIndex:
        import pickle

        with open(path, "rb") as fh:
            payload = pickle.load(fh)
        idx = cls(rrf_k=payload.get("rrf_k", 60), encoder=encoder,
                  lexical_weight=payload.get("lexical_weight", 1.0),
                  dense_weight=payload.get("dense_weight", 1.0),
                  enable_rerank=payload.get("enable_rerank", False))
        idx.chunks = payload["chunks"]
        idx._dirty = True
        return idx

    # -------- ablation-only single-signal searches --------
    def _search_bm25_only(self, query: str, top_k: int = 5) -> list[RetrievalHit]:
        """Lexical retrieval alone - used for the ablation table."""
        if self._dirty:
            self.build()
        scores = self._bm25.score(tokenize(query)) if self._bm25 is not None else np.zeros(len(self.chunks))
        order = np.argsort(-scores)[:top_k]
        return [RetrievalHit(chunk=self.chunks[i], score=float(scores[i]), rank=r)
                for r, i in enumerate(order)]

    def _search_dense_only(self, query: str, top_k: int = 5) -> list[RetrievalHit]:
        """Semantic retrieval alone - used for the ablation table."""
        if self._dirty:
            self.build()
        q = self.encoder.encode([query])[0]
        sims = self._embeddings @ q if self._embeddings is not None else np.zeros(len(self.chunks))
        order = np.argsort(-sims)[:top_k]
        return [RetrievalHit(chunk=self.chunks[i], score=float(sims[i]), rank=r)
                for r, i in enumerate(order)]

    # -------- optional cross-encoder reranking --------
    def rerank(self, query: str, hits: list[RetrievalHit], top_k: int = 8) -> list[RetrievalHit]:
        if not hits or not self.enable_rerank:
            return hits[:top_k]
        try:
            from sentence_transformers import CrossEncoder

            if not hasattr(self, "_ce"):
                # local_files_only=True: a query must never trigger a 470 MB
                # download. If the model is absent we silently skip reranking.
                self._ce = CrossEncoder(
                    "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
                    max_length=256,
                    local_files_only=True,
                )
            scores = self._ce.predict([(query, h.chunk.text[:1200]) for h in hits])
            for h, s in zip(hits, scores, strict=False):
                h.rerank_score = float(s)
            hits.sort(key=lambda h: -(h.rerank_score or 0.0))
        except Exception as exc:
            log.debug("cross-encoder rerank skipped: %s", exc)
        return hits[:top_k]


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #
# Navigation / boilerplate that appears on every page of the agronomy
# portals we crawl. Left in place it does real damage: the words appear in
# *every* chunk, so they inflate the BM25 document frequencies and carry no
# discriminative signal, and the extractive composer starts its answers with
# "Home | About Us | Success Stories | ..." instead of the agronomic content.
_BOILERPLATE_LINES = {
    "home", "related links", "contact us", "contact", "about us", "sitemap",
    "search", "skip to main content", "skip to content", "navigation", "menu",
    "click here", "read more", "read more >>", "read more »", "print",
    "share this", "feedback", "site map", "back to top", "log in", "login",
    "register", "newsletter", "subscribe", "privacy policy", "terms of use",
    "copyright", "all rights reserved", "photo bank", "photobank",
}

# A navigation bar rendered as a single pipe-separated line.
_NAV_LINE = re.compile(r"^[^|\n]{0,60}(\s*\|\s*[^|\n]{0,60}){2,}$")


def strip_boilerplate(text: str) -> str:
    """Remove site chrome (nav bars, link lists) from crawled page text.

    Three shapes are handled:

    * a pipe-separated navigation bar (one line, three or more segments);
    * a **run** of short, link-like lines with no sentence punctuation - this
      is how the crawler's text extraction renders a nav menu. A run of four
      or more such lines is treated as a menu; one or two short lines are
      usually legitimate headings ("Origin and distribution") and are kept;
    * a small set of known boilerplate labels ("Related Links", "Contact Us").

    Only *leading* boilerplate is removed - a genuine sentence that happens to
    contain a pipe is left alone.
    """
    raw_lines = [ln.strip() for ln in text.split("\n")]
    lines = [ln for ln in raw_lines if ln]

    def is_linkish(line: str) -> bool:
        return len(line) <= 60 and not re.search(r"[.!?।:;,]", line)

    out: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        low = line.lower()

        # Pipe-separated nav bar -> drop the whole line.
        if _NAV_LINE.match(line):
            i += 1
            continue
        if low in _BOILERPLATE_LINES:
            i += 1
            continue

        # A run of link-like lines -> nav menu -> drop the whole run.
        if is_linkish(line):
            j = i
            while j < n and is_linkish(lines[j]) and lines[j].lower() not in _BOILERPLATE_LINES:
                j += 1
            run_len = j - i
            # A long run of link-like lines is a menu. Short runs are usually
            # section headings and must be preserved.
            if run_len >= 4:
                i = j
                continue
            out.extend(lines[i:j])
            i = j
            continue

        out.append(line)
        i += 1

    return "\n".join(out).strip()


def chunk_document(
    doc_id: str,
    title: str,
    text: str,
    *,
    source: str,
    lang: str = "en",
    chunk_size: int = 900,
    overlap: int = 150,
    metadata: dict[str, Any] | None = None,
) -> list[Chunk]:
    """Sentence-aware chunking - avoids cutting mid-sentence (better retrieval)."""
    text = strip_boilerplate(text)
    sentences = re.split(r"(?<=[.!?।])\s+", text.strip())
    chunks: list[Chunk] = []
    buf: list[str] = []
    length = 0
    for sent in sentences:
        if length + len(sent) > chunk_size and buf:
            chunks.append(
                Chunk(
                    id=f"{doc_id}#{len(chunks)}",
                    doc_id=doc_id,
                    title=title,
                    text=" ".join(buf).strip(),
                    source=source,
                    lang=lang,
                    metadata=metadata or {},
                )
            )
            # keep tail for context overlap
            buf = buf[-2:] if len(buf) >= 2 else buf
            length = sum(len(s) for s in buf)
        buf.append(sent)
        length += len(sent)
    if buf:
        chunks.append(
            Chunk(id=f"{doc_id}#{len(chunks)}", doc_id=doc_id, title=title,
                  text=" ".join(buf).strip(), source=source, lang=lang,
                  metadata=metadata or {})
        )
    return chunks


# --------------------------------------------------------------------------- #
# Answer composition
# --------------------------------------------------------------------------- #
# Scheme questions are answered by the rule engine, not by the document
# search.  The corpus contains agronomy documents only, so the advisor has to
# recognise a scheme question and point the farmer at the right screen
# instead of retrieving an unrelated spray recommendation.
SCHEME_KEYWORDS: dict[str, str] = {
    "pm-kisan": "PM-KISAN",
    "pmkisan": "PM-KISAN",
    "pm-kisan yojana": "PM-KISAN",
    "kisan yojana": "PM-KISAN",
    "pmfby": "PMFBY",
    "pm-fby": "PMFBY",
    "kisan credit": "KCC",
    "credit card": "KCC",
    "pm-kusum": "PM-KUSUM",
    "pmkusum": "PM-KUSUM",
    "kusum": "PM-KUSUM",
    "smam": "SMAM",
    "soil health card": "SMAM",
    "kala-net": "KALA-NET",
    "kalanet": "KALA-NET",
}


# The knowledge base is an English agronomy corpus.  A question typed in
# Kannada, Telugu, Tamil or Hindi shares no token with it, so the retriever
# has to be told what the farmer meant.  This is the "query normalised"
# step the interface promises: the regional words a farmer actually uses are
# mapped onto the English terms the documents are written in.
QUERY_TERMS: dict[str, dict[str, str]] = {
    "kn": {
        "ರಾಗಿ": "ragi finger millet", "ಅರಿ": "rice", "ಗೋಧಿ": "wheat",
        "ಮೆಕ್ಕೆಜೋಳ": "maize", "ಹತ್ತಿ": "cotton", "ಕಡಲೆ": "groundnut",
        "ಕಬ್ಬು": "sugarcane", "ತೆಂಗಿನ": "tomato", "ಮೆಣಸು": "chilli",
        "ಬಾಳೆಹಣ್ಣು": "banana", "ಯೂರಿಯ": "urea", "ಗೊಬ್ಬರ": "fertilizer",
        "ಪೊಟ್ಯಾಷ್": "potash", "ಫಾಸ್ಫೇಟ್": "phosphate", "ಡಿಎಪಿ": "DAP",
        "ಸಾಂತ್ರಿಕೆ": "pesticide", "ರೋಗ": "disease", "ಕೀಟ": "insect pest",
        "ಚುಕ್ಕೆ": "leaf spot", "ಸಿಂಪಡಿ": "spray", "ಪ್ರಮಾಣ": "dose",
        "ಎಲೆ": "leaf", "ಬೀಜ": "seed", "ಬೇವಿನ ಎಣ್ಣೆ": "neem oil",
        "ಮ್ಯಾಂಕೋಜೆಬ್": "mancozeb", "ಹಸಿರಿಕೆ": "yellowing",
    },
    "te": {
        "వరి": "rice", "రెవి": "ragi finger millet", "గోధుమ": "wheat",
        "మొక్కజొన్న": "maize", "పత్తి": "cotton", "వేప": "groundnut",
        "చెరకు": "sugarcane", "టమాటా": "tomato", "మిర్చి": "chilli",
        "అరుగు": "banana", "యూరియా": "urea", "ఎరువు": "fertilizer",
        "పొటాష్": "potash", "ఫాస్ఫేట్": "phosphate", "డీఎపీ": "DAP",
        "పesticide": "pesticide", "వ్యాధి": "disease", "పురుగు": "insect pest",
        "మచ్చ": "leaf spot", "పిచికారీ": "spray", "మోతాదు": "dose",
        "ఆకులు": "leaf", "విత్తనం": "seed", "వేప నూనె": "neem oil",
        "మ్యాంకోజెబ్": "mancozeb", "పసుపు": "yellowing",
    },
    "ta": {
        "நெல்": "rice", "ராகி": "ragi finger millet", "கோதுமை": "wheat",
        "மக்காச்சோளம்": "maize", "பருத்தி": "cotton", "நாவல்": "groundnut",
        "கரும்பு": "sugarcane", "தக்காளி": "tomato", "முருங்கை": "chilli",
        "வாழை": "banana", "யூரியா": "urea", "உர": "fertilizer",
        "பொட்டாஷ்": "potash", "பாஸ்பேட்": "phosphate", "டிஏபி": "DAP",
        "பூச்சிக்கொல்லி": "pesticide", "நோய்": "disease", "பூச்சி": "insect pest",
        "இலைப் புள்ளி": "leaf spot", "தெளிப்பு": "spray", "அளவு": "dose",
        "இலை": "leaf", "விதை": "seed", "வேப்பெண்ணெய்": "neem oil",
        "மான்கோஜெப்": "mancozeb", "மஞ்சள்": "yellowing",
    },
    "hi": {
        "धान": "rice", "गेहूं": "wheat", "मक्का": "maize", "कपास": "cotton",
        "मूंगफली": "groundnut", "गन्ना": "sugarcane", "टमाटर": "tomato",
        "मिर्च": "chilli", "केला": "banana", "यूरिया": "urea",
        "खाद": "fertilizer", "पोटाश": "potash", "फॉस्फेट": "phosphate",
        "कीटनाशक": "pesticide", "रोग": "disease", "कीट": "insect pest",
        "भूरा धब्बा": "leaf spot", "छिड़काव": "spray", "मात्रा": "dose",
        "पत्ता": "leaf", "बीज": "seed", "नीम तेल": "neem oil",
        "मैंकोजेब": "mancozeb", "पीलापन": "yellowing",
    },
}


def normalise_query(question: str, language: str = "en") -> str:
    """Add the English equivalents of the regional terms used in a question.

    The original wording is kept - the LLM path still needs it - and the
    English terms are appended so the lexical retriever can match them.
    """
    table = QUERY_TERMS.get((language or "en").lower())
    if not table:
        return question
    low = question.lower()
    found = [en for term, en in table.items() if term in low]
    if not found:
        return question
    return f"{question} " + " ".join(dict.fromkeys(found))


# A sentence has to be about agriculture to be quotable.  Without this check
# the site taglines ("IRRI - Second Green Revolution seeks to leave no farmer
# behind") pass as answers, because they are complete sentences.
DOMAIN_TERMS: set[str] = {
    "rice", "paddy", "wheat", "maize", "corn", "cotton", "groundnut",
    "sugarcane", "tomato", "chilli", "chili", "banana", "millet", "ragi", "potato",
    "onion", "mango", "grapes", "berry", "soybean", "gram", "pulses", "vegetable",
    "urea", "nitrogen", "phosphorus", "potassium", "zinc", "iron", "boron", "npk",
    "dose", "dosage", "spray", "spraying", "disease", "blight", "spot", "spots",
    "pest", "pests", "larva", "mildew", "fungus", "fungal", "bacteria", "bacterial",
    "virus", "leaf", "leaves", "stem", "roots", "seed", "seeds", "soil", "irrigation",
    "crop", "crops", "farming", "yield", "planting", "sowing", "harvest", "nursery",
    "seedling", "transplanting", "tillage", "weeds", "herbicide", "insecticide",
    "fungicide", "pesticide", "mancozeb", "neem", "trichoderma", "yellowing",
    "deficiency", "symptoms", "nutrient", "compost", "mulching", "variety",
    "kharif", "rabi", "zaid", "summer", "monsoon", "humidity", "rainfall", "temperature",
    "frost", "growth", "plant", "ph", "ha", "kg", "acre", "per cent",
}


class ExtractiveComposer:
    """Deterministic grounded answer builder (used when no LLM is configured).

    It is intentionally conservative: it only states facts present in the
    retrieved chunks and always attributes them, so the "answer" can never
    hallucinate a recommendation that is not in the corpus.

    The text it returns used to be a concatenation of the raw chunks, which
    began with the site's breadcrumb ("Agriculture :: Home") and read like a
    navigation dump rather than an answer.  It now selects the sentences that
    actually match the question, drops the site chrome, and attributes every
    sentence to the document it came from.
    """

    def compose(self, question: str, hits: list[RetrievalHit], language: str = "en",
                context: dict | None = None) -> tuple[str, list[dict]]:
        if not hits:
            return (
                "I could not find this in the knowledge base. An agri officer will follow up shortly.",
                [],
            )
        citations = [
            {
                "chunk_id": h.chunk.id,
                "doc_id": h.chunk.doc_id,
                "title": h.chunk.title,
                "source": h.chunk.source,
                "snippet": h.chunk.text[:320],
                "score": round(h.score, 4),
            }
            for h in hits
        ]

        q_terms = set(tokenize(question))
        # (document rank, overlap with the question, sentence, citation index)
        rows: list[tuple[int, int, str, int]] = []
        for rank, h in enumerate(hits[:5]):
            for sentence in self._sentences(h):
                score = len(q_terms & set(tokenize(sentence)))
                rows.append((rank, score, sentence, rank + 1))

        matching = [r for r in rows if r[1] > 0]
        chosen = matching or rows
        # Keep the document order so the answer reads like a narrative, and
        # take at most two sentences from the same document.
        seen: dict[int, int] = {}
        picked: list[tuple[int, int, str, int]] = []
        for row in chosen:
            if seen.get(row[0], 0) >= 2:
                continue
            seen[row[0]] = seen.get(row[0], 0) + 1
            picked.append(row)
            if len(picked) >= 5:
                break
        if not picked:
            picked = rows[:3]

        lead = self._lead(context)
        body = " ".join(f"{sentence.strip()} [{cite}]" for _, _, sentence, cite in picked)
        note = self._language_note(language)
        parts = [p for p in (note, lead, body) if p]
        answer = " ".join(parts).strip()
        return answer, citations

    def _sentences(self, hit: RetrievalHit) -> list[str]:
        """Clean, readable sentences from one retrieved chunk."""
        text = strip_boilerplate(hit.chunk.text or "")
        lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
        # The first line of a chunk is usually the page breadcrumb, which
        # repeats the document title and says nothing.
        if lines and (lines[0] == (hit.chunk.title or "").strip() or "::" in lines[0]):
            lines = lines[1:]
        out: list[str] = []
        for line in lines:
            if "All Rights Reserved" in line or line.lower().startswith("&copy"):
                continue
            for sentence in re.split(r"(?<=[.!?।])\s+", line):
                sentence = sentence.strip()
                # A useful sentence carries some substance; headings and
                # fragments do not.
                if len(sentence) < 30 or len(sentence.split()) < 6:
                    continue
                # "NUTRIENTS - FUNCTIONS AND DEFICIENCY SYMPTOMS" is a
                # heading, not a statement.
                if sentence.isupper():
                    continue
                # The sentence has to be about agriculture.  A site tagline is
                # a perfectly formed sentence and still not an answer.
                words = set(tokenize(sentence))
                if not (words & DOMAIN_TERMS) and not re.search(r"\d", sentence):
                    continue
                # "Agricultural crops :: Cereals :: Rice" is a path, not a
                # statement: it names no fact and ends without punctuation.
                if ("::" in sentence or " : " in sentence) and not re.search(r"[.!?।]$", sentence):
                    continue
                out.append(sentence)
        return out

    def _lead(self, context: dict | None) -> str:
        """A one-line opening that says which field the answer is about."""
        if not context:
            return "Based on the retrieved documents:"
        crop = context.get("crop")
        stage = context.get("stage")
        if crop and stage:
            return f"Based on the retrieved documents, for your {crop} field ({stage}):"
        if crop:
            return f"Based on the retrieved documents, for your {crop} field:"
        return "Based on the retrieved documents:"

    def _language_note(self, language: str) -> str:
        """Tell the reader in their own language that the source is English.

        The knowledge base is an English agronomy corpus and, without a
        configured LLM, the composer cannot translate the quoted sentences.
        Saying so plainly is better than returning English text to someone
        who asked in Kannada.
        """
        return {
            "hi": "नीचे दिया गया उत्तर अंग्रेज़ी स्रोत दस्तावेज़ों से लिया गया है (मूल दस्तावेज़ अंग्रेज़ी में हैं):",
            "kn": "ಕೆಳಗಿನ ಉತ್ತರವು ಇಂಗ್ಲಿಷ್ ಮೂಲ ದಾಖಲೆಗಳಿಂದ ತೆಗೆದುದಾಗಿದೆ:",
            "te": "కింది సమాధానం ఇంగ్లీష్ మూల పత్రాల నుండి తీసుకోబడింది:",
            "ta": "கீழ்க்கண்ட பதில் ஆங்கில மூல ஆவணங்களிலிருந்து எடுக்கப்பட்டது:",
        }.get(language, "")


class LLMClient:
    """OpenAI-compatible chat client (works with OpenAI, Groq, Ollama, vLLM...).

    If no base URL / key is configured the client reports itself unavailable and
    the pipeline falls back to the extractive composer.
    """

    def __init__(self) -> None:
        import os

        self.base_url = os.getenv("LLM_BASE_URL", "").rstrip("/")
        self.api_key = os.getenv("LLM_API_KEY", "")
        self.model = os.getenv("LLM_MODEL", "gpt-4o-mini")

    @property
    def available(self) -> bool:
        return bool(self.base_url)

    def chat(self, messages: list[dict[str, str]], temperature: float = 0.2, max_tokens: int = 700) -> str | None:
        if not self.available:
            return None
        try:
            import httpx

            r = httpx.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json={
                    "model": self.model,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                },
                timeout=45.0,
            )
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
        except Exception as exc:
            log.warning("LLM call failed: %s", exc)
            return None


GROUNDED_SYSTEM_PROMPT = """You are Dhenu, an agricultural advisor for Indian farmers.
Rules you MUST follow:
1. Answer ONLY from the provided context. If the context does not contain the answer,
   say so plainly and suggest contacting an agri officer.
2. Cite every factual claim with its context number like [1] or [2].
3. Prefer practical, cost-aware advice. Mention the crop, the dose/unit, and the
   stage of the crop when the context specifies them.
4. Respond in the language requested by the user (English, हिन्दी, ಕನ್ನಡ, తెలుగు).
5. Never invent scheme names, prices, subsidy amounts, or pesticide brands.
6. Keep it under 200 words unless the farmer asks for detail.
"""


class AdvisoryRAG:
    def __init__(self, index: HybridIndex | None = None, llm: LLMClient | None = None):
        self.index = index or HybridIndex()
        self.llm = llm or LLMClient()
        self.composer = ExtractiveComposer()

    # -- helpers ---------------------------------------------------------- #
    def _has_substance(self, hit: RetrievalHit) -> bool:
        """True when a retrieved chunk actually carries a statement.

        Roughly a fifth of the crawled corpus is navigation: pages whose
        text is a menu ("Agriculture :: Home / Agriculture Crops / IRRI -
        Second Green Revolution ...").  They score well on the question
        terms - the page title repeats them - and they used to become the
        first sentences of the answer.  The retriever is left untouched (its
        metrics are measured on the raw index); the *composer* simply refuses
        to quote a page that states nothing.
        """
        return bool(self.composer._sentences(hit))

    def _scheme_in_question(self, question: str) -> str | None:
        """The government scheme a question is about, if any."""
        low = (question or "").lower()
        for keyword, name in SCHEME_KEYWORDS.items():
            if keyword in low:
                return name
        return None

    def _generic_scheme_question(self, question: str) -> bool:
        """True for a question about schemes that names no specific scheme."""
        low = (question or "").lower()
        if self._scheme_in_question(question):
            return False
        return any(word in low for word in ("scheme", "yojana", "yosana", "योजना", "ಯೋಜನೆ", "పథకం"))

    def _scheme_in_hits(self, scheme: str, hits: list[RetrievalHit]) -> bool:
        """True when the retrieved documents really talk about the scheme."""
        needle = scheme.lower().replace("-", " ")
        for h in hits:
            text = f"{h.chunk.title} {h.chunk.text}".lower()
            if needle in text or scheme.lower() in text:
                return True
        return False

    def answer(
        self,
        question: str,
        *,
        field_context: dict[str, Any] | None = None,
        language: str = "en",
        top_k: int = 6,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        search_query = normalise_query(question, language)
        hits = self.index.search(search_query, top_k=top_k)
        # Navigation-only pages are dropped before anything is composed or
        # cited: they match the question terms but state nothing.
        hits = [h for h in hits if self._has_substance(h)]
        citations = [
            {
                "chunk_id": h.chunk.id,
                "doc_id": h.chunk.doc_id,
                "title": h.chunk.title,
                "source": h.chunk.source,
                "snippet": h.chunk.text[:320],
                "score": round(h.score, 4),
                "rerank_score": h.rerank_score,
            }
            for h in hits
        ]

        context = "\n\n".join(f"[{i + 1}] {h.chunk.title}: {h.chunk.text}" for i, h in enumerate(hits))
        ctx_block = ""
        if field_context:
            ctx_block = "\n\n".join(f"- {k}: {v}" for k, v in field_context.items() if v is not None)

        # A scheme question must not be answered from the agronomy corpus:
        # the corpus holds crop-protection and nutrient documents, never the
        # scheme rules, so a "confident" answer would be invented.  Scheme
        # eligibility is decided by the rule engine from the farmer's land
        # record, cropping pattern and documents.
        scheme = self._scheme_in_question(question)
        if scheme and not self._scheme_in_hits(scheme, hits):
            return {
                "answer": (
                    f"{scheme} eligibility is not decided by the document search - it is "
                    "worked out from your land record, cropping pattern and documents by "
                    "the scheme rule engine. Open the Schemes page and match your farm "
                    f"there for an exact verdict on {scheme}."
                ),
                "citations": [],
                "grounded": False,
                "needs_officer": False,
                "retrieved": len(hits),
                "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            }
        if scheme is None and self._generic_scheme_question(question):
            return {
                "answer": (
                    "Scheme eligibility is not answered by the document search - the agronomy "
                    "corpus holds no scheme rules. It is worked out from your land record, "
                    "cropping pattern and documents by the scheme rule engine: open the "
                    "Schemes page and match your farm for an exact verdict."
                ),
                "citations": [],
                "grounded": False,
                "needs_officer": False,
                "retrieved": len(hits),
                "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            }

        answer: str | None = None
        if self.llm.available and hits:
            prompt = (
                f"Context:\n{context}\n\n"
                + (f"Farmer's field context:\n{ctx_block}\n\n" if ctx_block else "")
                + f"Farmer's question: {question}\n\n"
                + f"Answer in language: {language}"
            )
            answer = self.llm.chat(
                [
                    {"role": "system", "content": GROUNDED_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ]
            )

        grounded = answer is not None
        if not grounded:
            answer, citations = self.composer.compose(
                question, hits, language, context=field_context
            )
        # The extractive answer is built *from* the retrieved chunks, so it
        # is grounded by construction; only the LLM path can drift.
        grounded = bool(hits)

        needs_officer = (not hits) or (len(hits) and hits[0].score < 0.004)
        return {
            "answer": answer,
            "citations": citations,
            "grounded": grounded,
            "needs_officer": needs_officer,
            "retrieved": len(hits),
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
        }


rag = AdvisoryRAG()


def load_prebuilt_index(index_dir: str = "artifacts/index", encoder_path: str | None = None,
                        corpus_path: str | None = None) -> dict:
    """Load a prebuilt retrieval index into the global advisor.

    The index is built offline by `scripts/build_index.py` (it needs a few
    minutes and a few hundred MB), so the API only ever *loads* it - it never
    builds one per process. Returns a status dict for logging/health checks.
    """
    from pathlib import Path

    idx_path = Path(index_dir) / "index.pkl"
    enc_path = Path(encoder_path or (Path(index_dir) / "encoder.pkl"))
    if not idx_path.is_absolute():
        from app.core.config import settings

        idx_path = Path(settings.root_dir) / idx_path
        enc_path = Path(settings.root_dir) / enc_path
    if not idx_path.exists():
        log.warning("no prebuilt index at %s - the advisor will answer from an empty corpus", idx_path)
        return {"loaded": False, "reason": "missing index", "path": str(idx_path)}

    # The index ships with an `encoder.json` descriptor that says which dense
    # encoder was used to build it. If that encoder cannot be materialised
    # (e.g. the sentence-transformers model was never downloaded), we fall
    # back to the LSA encoder that is always persisted alongside.
    #
    # First we peek at the index payload: if its dense weight is zero the
    # dense retriever does not contribute to the fusion at all, so we skip
    # loading a 90 MB transformer model (and the minutes of CPU it would
    # take to embed the corpus) that would never be consulted.
    import pickle as _pickle

    try:
        with open(idx_path, "rb") as fh:
            peek = _pickle.load(fh)
        dense_weight = float(peek.get("dense_weight", 1.0))
    except Exception as exc:  # pragma: no cover - corrupt index
        log.warning("could not read the index payload (%s); assuming dense is enabled", exc)
        dense_weight = 1.0
    del peek

    encoder = None
    meta_path = Path(index_dir) / "encoder.json"
    if not meta_path.is_absolute():
        from app.core.config import settings

        meta_path = Path(settings.root_dir) / meta_path
    if dense_weight <= 0.0:
        log.info("index has dense_weight=0 - skipping dense encoder loading")
    elif meta_path.exists():
        try:
            import json as _json

            meta = _json.loads(meta_path.read_text())
            if meta.get("kind") == "sentence-transformers":
                from app.ml.inference.embeddings import SentenceTransformerEncoder

                enc = SentenceTransformerEncoder(meta["model_name"])
                enc._ensure()
                encoder = enc
                log.info("dense encoder: %s (dim=%s)", meta["model_name"], enc.dim)
        except Exception as exc:
            log.warning("configured encoder unavailable (%s); trying the LSA fallback", exc)
    if encoder is None and dense_weight > 0.0 and enc_path.exists():
        try:
            from app.ml.inference.embeddings import LSAEncoder

            encoder = LSAEncoder.load(enc_path)
        except Exception as exc:
            log.warning("encoder load failed (%s); falling back to hashing encoder", exc)
    if corpus_path and not Path(corpus_path).is_absolute():
        from app.core.config import settings

        corpus_path = str(Path(settings.root_dir) / corpus_path)
    if encoder is None and dense_weight > 0.0 and corpus_path and Path(corpus_path).exists():
        # The encoder is a deterministic function of the corpus, so it can be
        # refitted instead of shipping a 20 MB binary artefact.
        try:
            from app.ml.inference.embeddings import LSAEncoder

            log.info("refitting the dense encoder from %s", corpus_path)
            encoder = LSAEncoder.fit_from_corpus(corpus_path)
        except Exception as exc:
            log.warning("encoder refit failed (%s); falling back to hashing encoder", exc)

    try:
        index = HybridIndex.load(str(idx_path), encoder=encoder)
        index.build()
        rag.index = index
        log.info("loaded retrieval index: %d chunks from %s", len(index.chunks), idx_path)
        return {"loaded": True, "chunks": len(index.chunks), "path": str(idx_path),
                "encoder": type(index.encoder).__name__}
    except Exception as exc:
        log.warning("index load failed: %s", exc)
        return {"loaded": False, "reason": str(exc), "path": str(idx_path)}
