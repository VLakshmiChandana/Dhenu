#!/usr/bin/env python3
"""Build the RAG retrieval index from the crawled corpus and evaluate it.

    python scripts/build_index.py --corpus data/corpus/documents.jsonl \
        --out artifacts/index

Produces
--------
  artifacts/index/index.pkl         chunked corpus + BM25 stats
  artifacts/index/encoder.pkl        fitted LSA encoder
  artifacts/index/golden_queries.jsonl  the retrieval evaluation set
  results/retrieval_metrics.json     Recall@5 / MRR@5 / nDCG@5 (+ ablations)

The golden query set is authored to reflect what a farmer actually types.
Relevance is defined by *content*: a chunk is relevant to a query if it
contains the expected disease/topic term. That keeps the ground truth
independent of any particular retrieval implementation.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.ml.inference.embeddings import LSAEncoder
from app.ml.inference.rag import Chunk, HybridIndex, chunk_document

# --------------------------------------------------------------------------- #
# Golden retrieval set: real farmer questions + the term that defines relevance
# --------------------------------------------------------------------------- #
GOLDEN_QUERIES: list[tuple[str, str, str]] = [
    ("My rice crop has brown spots on the leaves, what should I spray?", "brown spot", "disease"),
    ("How do I control blast disease in paddy?", "blast", "disease"),
    ("What is the recommended fungicide dose for sheath blight in rice?", "sheath blight", "disease"),
    ("Leaves of my tomato plant are turning yellow from the bottom, what disease is this?", "wilt", "disease"),
    ("How do I control downy mildew in grape?", "downy mildew", "disease"),
    ("What spray is recommended for powdery mildew in chilli?", "powdery mildew", "disease"),
    ("I see brown rust pustules on wheat leaves, what to do?", "rust", "disease"),
    ("My groundnut crop has leaf spot disease, suggest a management measure", "leaf spot", "disease"),
    ("How much mancozeb should I mix per litre for leaf spot?", "mancozeb", "disease"),
    ("What is the dose of carbendazim for anthracnose control?", "carbendazim", "disease"),
    ("Tell me about trichoderma viride as a biocontrol agent", "trichoderma", "disease"),
    ("When should I spray copper sulphate in my tomato field?", "copper sulphate", "disease"),
    ("How do I apply neem oil to control insect pests?", "neem", "disease"),
    ("What are the symptoms of tomato mosaic virus?", "mosaic", "disease"),
    ("Recommended spacing for rice transplanting", "spacing", "agronomy"),
    ("How much nitrogen and potassium do I apply for ragi per hectare?", "ragi", "agronomy"),
    ("What is the recommended seed treatment for groundnut?", "seed", "agronomy"),
    ("Which variety of maize is suitable for rainfed farming in Karnataka?", "maize", "agronomy"),
    ("How much gypsum should I apply to groundnut to fill calcium deficiency?", "gypsum", "agronomy"),
    ("What is the cost of cultivation of rice per hectare?", "cost of cultivation", "agronomy"),
    ("How do I use fertigation to improve nutrient use efficiency?", "fertigation", "agronomy"),
    ("What is integrated weed management for field crops?", "weed", "agronomy"),
    ("Which weeds are harmful to crops?", "harmful", "agronomy"),
    ("What is the right harvesting criterion for paddy?", "harvest", "agronomy"),
    ("How do I improve crop yield with better agronomy?", "yield", "agronomy"),
    ("Tell me about soil health and nutrient management", "soil", "agronomy"),
    ("How much irrigation is required for ragi?", "irrigation", "agronomy"),
    ("What is the crop protection advisory for the current season?", "crop protection", "advisory"),
    ("What pesticides are registered for use in agriculture?", "pesticide", "advisory"),
    ("Explain the components of integrated pest management", "integrated pest management", "advisory"),
    ("What is crop quarantine?", "quarantine", "advisory"),
    ("How do I control nematodes in my field?", "nematode", "advisory"),
    ("What are the available government schemes for farmers?", "scheme", "scheme"),
    ("Which agricultural schemes are listed for the department of agriculture?", "department of agriculture", "scheme"),
    ("What are the major activities and application forms for farm schemes?", "application form", "scheme"),
    ("How do I choose the right seed variety for the season?", "variety", "agronomy"),
    ("Tell me about the different growth stages of the crop", "season", "agronomy"),
    ("What is the sowing time for soybean?", "soybean", "agronomy"),
    ("How is green gram cultivated?", "green gram", "agronomy"),
    ("What is the cost of cultivation of groundnut?", "groundnut", "agronomy"),
]


def load_documents(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def build_chunks(docs: list[dict], chunk_size: int = 900, overlap: int = 150) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in docs:
        chunks.extend(
            chunk_document(
                doc["id"], doc["title"], doc["text"],
                source=doc["source"], chunk_size=chunk_size, overlap=overlap,
                metadata={"url": doc["url"], "chars": doc["chars"]},
            )
        )
    return chunks


def relevant_ids(chunks: list[Chunk], term: str) -> set[str]:
    term_l = term.lower()
    return {c.id for c in chunks if term_l in c.text.lower()}


def evaluate(index: HybridIndex, queries: list[tuple[str, str, str]], k: int = 5) -> dict:
    """Recall@k, MRR@k and nDCG@k over the golden query set."""
    import numpy as np

    recalls, mrrs, ndcgs, details = [], [], [], []
    for question, term, category in queries:
        gold = relevant_ids(index.chunks, term)
        if not gold:
            continue
        hits = index.search(question, top_k=k)
        retrieved = [h.chunk.id for h in hits]
        hit_set = set(retrieved)

        recalls.append(len(hit_set & gold) / len(gold))

        rr = 0.0
        for i, cid in enumerate(retrieved):
            if cid in gold:
                rr = 1.0 / (i + 1)
                break
        mrrs.append(rr)

        dcg = sum(1.0 / np.log2(i + 2) for i, cid in enumerate(retrieved) if cid in gold)
        idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(gold), k)))
        ndcgs.append(dcg / idcg if idcg else 0.0)

        details.append({
            "question": question,
            "term": term,
            "category": category,
            "relevant_total": len(gold),
            "retrieved_top1": retrieved[0] if retrieved else None,
            "hit@1": 1.0 if retrieved and retrieved[0] in gold else 0.0,
            "hit@5": float(len(hit_set & gold) > 0),
        })

    return {
        "recall@5": round(float(np.mean(recalls)) if recalls else 0.0, 4),
        "mrr@5": round(float(np.mean(mrrs)) if mrrs else 0.0, 4),
        "ndcg@5": round(float(np.mean(ndcgs)) if ndcgs else 0.0, 4),
        "hit@1": round(float(np.mean([d["hit@1"] for d in details])) if details else 0.0, 4),
        "hit@5": round(float(np.mean([d["hit@5"] for d in details])) if details else 0.0, 4),
        "n_queries": len(details),
        "per_query": details,
    }


def ablations(index: HybridIndex, queries, k: int = 5) -> dict:
    """Compare BM25-only, dense-only and the fused hybrid index."""
    import numpy as np

    results = {}
    for mode in ("bm25", "dense", "hybrid"):
        recalls, mrrs = [], []
        for question, term, _ in queries:
            gold = relevant_ids(index.chunks, term)
            if not gold:
                continue
            if mode == "bm25":
                hits = index._search_bm25_only(question, top_k=k)
            elif mode == "dense":
                hits = index._search_dense_only(question, top_k=k)
            else:
                hits = index.search(question, top_k=k)
            retrieved = [h.chunk.id for h in hits]
            recalls.append(len(set(retrieved) & gold) / len(gold))
            rr = 0.0
            for i, cid in enumerate(retrieved):
                if cid in gold:
                    rr = 1.0 / (i + 1)
                    break
            mrrs.append(rr)
        results[mode] = {
            "recall@5": round(float(np.mean(recalls)) if recalls else 0.0, 4),
            "mrr@5": round(float(np.mean(mrrs)) if mrrs else 0.0, 4),
        }
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/corpus/documents.jsonl")
    ap.add_argument("--out", default="artifacts/index")
    ap.add_argument("--chunk-size", type=int, default=900)
    ap.add_argument("--overlap", type=int, default=150)
    ap.add_argument("--n-components", type=int, default=256)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--lexical-weight", type=float, default=1.0,
                    help="BM25 weight in the weighted-RRF fusion")
    ap.add_argument("--dense-weight", type=float, default=1.0,
                    help="dense weight in the weighted-RRF fusion. The golden-set "
                         "sweep (scripts/compare_encoders.py) selected 0.0 - the "
                         "lexical retriever alone beat the fusion - so the shipped "
                         "index is built with --dense-weight 0.0. Keep it "
                         "reproducible from the script rather than by hand-editing "
                         "the pickle.")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    docs = load_documents(Path(args.corpus))
    print(f"loaded {len(docs)} documents ({sum(d['chars'] for d in docs):,} chars)")

    chunks = build_chunks(docs, args.chunk_size, args.overlap)
    print(f"chunked into {len(chunks)} chunks")

    t0 = time.time()
    encoder = LSAEncoder(n_components=args.n_components).fit(
        [f"{c.title}. {c.text}" for c in chunks]
    )
    index = HybridIndex(encoder=encoder,
                        lexical_weight=args.lexical_weight,
                        dense_weight=args.dense_weight)
    index.extend(chunks)
    index.build()
    print(f"index built in {time.time() - t0:.1f}s (dense dim={encoder.dim})")

    index.save(str(out / "index.pkl"))
    encoder.save(out / "encoder.pkl")
    print(f"saved -> {out/'index.pkl'}, {out/'encoder.pkl'}")

    # ---- golden queries ----
    gq_path = out / "golden_queries.jsonl"
    with gq_path.open("w") as fh:
        for question, term, category in GOLDEN_QUERIES:
            fh.write(json.dumps({"question": question, "term": term, "category": category}) + "\n")
    print(f"wrote {len(GOLDEN_QUERIES)} golden queries -> {gq_path}")

    # ---- evaluate ----
    metrics = evaluate(index, GOLDEN_QUERIES, k=args.top_k)
    print("\n=== RETRIEVAL METRICS (hybrid BM25 + dense, RRF) ===")
    for key in ("recall@5", "mrr@5", "ndcg@5", "hit@1", "hit@5", "n_queries"):
        print(f"  {key:12s} {metrics[key]}")

    print("\n=== ABLATIONS ===")
    abl = ablations(index, GOLDEN_QUERIES, k=args.top_k)
    for mode, m in abl.items():
        print(f"  {mode:8s} recall@5={m['recall@5']:.4f}  mrr@5={m['mrr@5']:.4f}")
    metrics["ablations"] = abl

    Path("results").mkdir(exist_ok=True)
    Path("results/retrieval_metrics.json").write_text(json.dumps(metrics, indent=2))
    print("\nsaved -> results/retrieval_metrics.json")


if __name__ == "__main__":
    main()
