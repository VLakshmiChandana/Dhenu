#!/usr/bin/env python3
"""Compare dense encoders for the RAG advisor and pick the fusion weights.

    python scripts/compare_encoders.py --phase lsa
    python scripts/compare_encoders.py --phase minilm
    python scripts/compare_encoders.py --phase merge

Answers three questions with measurements, not vibes:

1. Is a pretrained sentence-transformer (all-MiniLM-L6-v2) better than the
   corpus-fitted LSA encoder for *this* corpus?
2. Does the hybrid (BM25 + dense, weighted RRF) beat either retriever alone?
3. How much does each retriever help on **paraphrased** farmer questions, where
   the exact disease term is absent from the query?

The phases run as separate processes on purpose: sklearn's randomised SVD
peaks at ~350 MB and a sentence-transformers model adds ~350 MB on top, so
running both in one process on a 2 GB box gets OOM-killed.

Writes
-------
  results/encoder_comparison.json   full ablation tables
  artifacts/index/index.pkl         the winning index
  artifacts/index/encoder.pkl       the winning encoder (LSA) or encoder.json (ST)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))

import numpy as np
from app.ml.inference.embeddings import LSAEncoder, SentenceTransformerEncoder
from app.ml.inference.rag import HybridIndex, chunk_document

from scripts.build_index import GOLDEN_QUERIES

# --------------------------------------------------------------------------- #
# Paraphrase set: the same intent, but *without* the disease term.
#
# This is the case a pure BM25 retriever cannot win: the farmer describes the
# symptom instead of naming the disease, so there is no token overlap with the
# document title but there is a clear semantic match.
# --------------------------------------------------------------------------- #
PARAPHRASE_QUERIES: list[tuple[str, str, str]] = [
    ("There are small brown lesions on my paddy leaves, what should I spray?", "brown spot", "disease"),
    ("Plants are dying from the base of the stem in my tomato farm", "wilt", "disease"),
    ("White powdery coating all over the leaves of my grape vine", "downy mildew", "disease"),
    ("Orange rusty pustules spreading on my wheat crop", "rust", "disease"),
    ("Black spots with concentric rings on the older leaves", "early blight", "disease"),
    ("Leaf tips are burning and turning dry in my field", "leaf scorch", "disease"),
    ("How many kilos of fertiliser do I need for one acre of ragi?", "ragi", "agronomy"),
    ("When should I transplant my paddy seedlings to the main field?", "spacing", "agronomy"),
]

WEIGHT_GRID = [(lw, dw) for lw in (1.0, 0.75, 0.5, 0.25) for dw in (0.0, 0.25, 0.5, 0.75, 1.0)
               if not (lw == 0.0 and dw == 0.0)]


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def load_documents(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def build_chunks(docs: list[dict], chunk_size: int = 900, overlap: int = 150):
    chunks = []
    for doc in docs:
        chunks.extend(
            chunk_document(
                doc["id"], doc["title"], doc["text"],
                source=doc["source"], chunk_size=chunk_size, overlap=overlap,
                metadata={"url": doc["url"], "chars": doc["chars"]},
            )
        )
    return chunks


def relevant_ids(chunks, term: str) -> set[str]:
    t = term.lower()
    return {c.id for c in chunks if t in c.text.lower()}


def score_retrieval(index: HybridIndex, queries, mode: str, k: int = 5) -> dict:
    """hit@1 / hit@5 / MRR@5 / nDCG@5 over a golden query set."""
    hit1, hit5, mrr, ndcg = [], [], [], []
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
        hs = set(retrieved)
        hit1.append(1.0 if retrieved and retrieved[0] in gold else 0.0)
        hit5.append(1.0 if hs & gold else 0.0)
        rr = 0.0
        for i, cid in enumerate(retrieved):
            if cid in gold:
                rr = 1.0 / (i + 1)
                break
        mrr.append(rr)
        dcg = sum(1.0 / np.log2(i + 2) for i, cid in enumerate(retrieved) if cid in gold)
        idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(gold), k)))
        ndcg.append(dcg / idcg if idcg else 0.0)
    return {
        "hit@1": round(float(np.mean(hit1)), 4) if hit1 else 0.0,
        "hit@5": round(float(np.mean(hit5)), 4) if hit5 else 0.0,
        "mrr@5": round(float(np.mean(mrr)), 4) if mrr else 0.0,
        "ndcg@5": round(float(np.mean(ndcg)), 4) if ndcg else 0.0,
        "n_queries": len(hit1),
    }


def evaluate_encoder(index: HybridIndex, name: str, golden, para) -> dict:
    out = {"encoder": name}
    for mode in ("bm25", "dense", "hybrid"):
        out[f"{mode}/golden"] = score_retrieval(index, golden, mode)
        out[f"{mode}/paraphrase"] = score_retrieval(index, para, mode)
    return out


def sweep_weights(index: HybridIndex, encoder_name: str, golden, para) -> list[dict]:
    rows = []
    for lw, dw in WEIGHT_GRID:
        index.lexical_weight, index.dense_weight = lw, dw
        g = score_retrieval(index, golden, "hybrid")
        p = score_retrieval(index, para, "hybrid")
        rows.append({
            "encoder": encoder_name,
            "lexical_weight": lw,
            "dense_weight": dw,
            "golden_mrr": g["mrr@5"], "golden_hit@1": g["hit@1"], "golden_hit@5": g["hit@5"],
            "paraphrase_mrr": p["mrr@5"], "paraphrase_hit@1": p["hit@1"],
            # exact-name queries dominate the real traffic, so they carry most
            # of the weight; paraphrases keep a floor under the dense side.
            "combined_score": round(g["mrr@5"] * 0.65 + p["mrr@5"] * 0.35, 4),
        })
    rows.sort(key=lambda r: -r["combined_score"])
    return rows


def print_sweep(rows: list[dict], top: int = 10) -> None:
    print(f"  {'enc':<8}{'lex':>6}{'den':>6}{'g_mrr':>8}{'g_h1':>8}{'g_h5':>8}{'p_mrr':>8}{'p_h1':>8}{'comb':>8}")
    for row in rows[:top]:
        print(f"  {row['encoder']:<8}{row['lexical_weight']:>6}{row['dense_weight']:>6}"
              f"{row['golden_mrr']:>8}{row['golden_hit@1']:>8}{row['golden_hit@5']:>8}"
              f"{row['paraphrase_mrr']:>8}{row['paraphrase_hit@1']:>8}{row['combined_score']:>8}")


# --------------------------------------------------------------------------- #
# phases
# --------------------------------------------------------------------------- #
def phase_lsa(args) -> dict:
    docs = load_documents(Path(args.corpus))
    chunks = build_chunks(docs)
    texts = [f"{c.title}. {c.text}" for c in chunks]
    print(f"corpus: {len(docs)} documents -> {len(chunks)} chunks")

    t0 = time.time()
    lsa = LSAEncoder(n_components=args.n_components).fit(texts)
    print(f"LSA fitted in {time.time() - t0:.1f}s, dim={lsa.dim}")

    index = HybridIndex(encoder=lsa, lexical_weight=1.0, dense_weight=1.0)
    index.extend(chunks)
    index.build()

    ev = evaluate_encoder(index, "lsa-256", GOLDEN_QUERIES, PARAPHRASE_QUERIES)
    sweep = sweep_weights(index, "lsa", GOLDEN_QUERIES, PARAPHRASE_QUERIES)
    print_sweep(sweep)

    out = {"encoder": "lsa", "class": "LSAEncoder", "evaluation": ev, "weight_sweep": sweep}
    Path(args.results).parent.mkdir(parents=True, exist_ok=True)
    Path(args.tmp).parent.mkdir(parents=True, exist_ok=True)
    Path(args.tmp).write_text(json.dumps(out, indent=2))
    print(f"wrote {args.tmp}")
    return out


def phase_minilm(args) -> dict:
    docs = load_documents(Path(args.corpus))
    chunks = build_chunks(docs)

    try:
        encoder = SentenceTransformerEncoder(args.st_model)
        encoder._ensure()
    except Exception as exc:
        print(f"sentence-transformers unavailable ({exc}); skipping phase")
        return {"encoder": "minilm", "available": False, "reason": str(exc)}

    print(f"loaded {args.st_model}, dim={encoder.dim}")
    t0 = time.time()
    index = HybridIndex(encoder=encoder, lexical_weight=1.0, dense_weight=1.0)
    index.extend(chunks)
    index.build()
    print(f"encoded {len(chunks)} chunks in {time.time() - t0:.1f}s")

    ev = evaluate_encoder(index, args.st_model, GOLDEN_QUERIES, PARAPHRASE_QUERIES)
    sweep = sweep_weights(index, "minilm", GOLDEN_QUERIES, PARAPHRASE_QUERIES)
    print_sweep(sweep)

    out = {"encoder": "minilm", "class": "SentenceTransformerEncoder", "model_name": args.st_model,
           "available": True, "evaluation": ev, "weight_sweep": sweep}
    Path(args.tmp).parent.mkdir(parents=True, exist_ok=True)
    Path(args.tmp).write_text(json.dumps(out, indent=2))
    print(f"wrote {args.tmp}")
    return out


def phase_merge(args) -> dict:
    lsa_p = Path("results/_enc_lsa.json")
    minilm_p = Path("results/_enc_minilm.json")
    lsa = json.loads(lsa_p.read_text()) if lsa_p.exists() else None
    minilm = json.loads(minilm_p.read_text()) if minilm_p.exists() else None

    sweep = []
    if lsa:
        sweep += lsa["weight_sweep"]
    if minilm and minilm.get("available"):
        sweep += minilm["weight_sweep"]
    if not sweep:
        raise SystemExit("no phase results to merge - run --phase lsa first")
    sweep.sort(key=lambda r: -r["combined_score"])

    best = sweep[0]
    print(f"BEST: encoder={best['encoder']} lexical={best['lexical_weight']} dense={best['dense_weight']} "
          f"combined={best['combined_score']}")

    # Rebuild the winning index so the persisted artefact matches the choice.
    docs = load_documents(Path(args.corpus))
    chunks = build_chunks(docs)
    texts = [f"{c.title}. {c.text}" for c in chunks]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if best["encoder"] == "minilm" and minilm and minilm.get("available"):
        encoder = SentenceTransformerEncoder(minilm["model_name"])
        index = HybridIndex(encoder=encoder, lexical_weight=best["lexical_weight"],
                            dense_weight=best["dense_weight"])
        (out_dir / "encoder.json").write_text(json.dumps(
            {"kind": "sentence-transformers", "model_name": minilm["model_name"]}, indent=2))
    else:
        encoder = LSAEncoder(n_components=args.n_components).fit(texts)
        index = HybridIndex(encoder=encoder, lexical_weight=best["lexical_weight"],
                            dense_weight=best["dense_weight"])
        (out_dir / "encoder.json").write_text(json.dumps({"kind": "lsa"}, indent=2))
    index.extend(chunks)
    index.build()

    final = {
        "golden": score_retrieval(index, GOLDEN_QUERIES, "hybrid"),
        "paraphrase": score_retrieval(index, PARAPHRASE_QUERIES, "hybrid"),
        "lexical_only": score_retrieval(index, GOLDEN_QUERIES, "bm25"),
        "dense_only": score_retrieval(index, GOLDEN_QUERIES, "dense"),
    }
    print(f"  final hybrid golden: hit@1={final['golden']['hit@1']} hit@5={final['golden']['hit@5']} "
          f"mrr={final['golden']['mrr@5']} ndcg={final['golden']['ndcg@5']}")
    print(f"  final hybrid paraphrase: hit@1={final['paraphrase']['hit@1']} "
          f"mrr={final['paraphrase']['mrr@5']}")

    results = {
        "corpus": {"documents": len(docs), "chunks": len(chunks),
                   "chars": sum(d["chars"] for d in docs)},
        "golden_queries": len(GOLDEN_QUERIES),
        "paraphrase_queries": len(PARAPHRASE_QUERIES),
        "encoders": {
            "lsa": lsa["evaluation"] if lsa else None,
            "minilm": minilm["evaluation"] if minilm and minilm.get("available") else None,
        },
        "weight_sweep": sweep[:25],
        "selected": {
            "encoder": best["encoder"],
            "lexical_weight": best["lexical_weight"],
            "dense_weight": best["dense_weight"],
            "final_metrics": final,
        },
    }
    Path(args.results).parent.mkdir(parents=True, exist_ok=True)
    Path(args.results).write_text(json.dumps(results, indent=2))
    print(f"wrote {args.results}")

    index.save(str(out_dir / "index.pkl"))
    if isinstance(encoder, LSAEncoder):
        encoder.save(out_dir / "encoder.pkl")
    else:
        # Also persist the LSA encoder so the API still works if the ST model
        # cannot be downloaded at runtime.
        LSAEncoder(n_components=args.n_components).fit(texts).save(out_dir / "encoder.pkl")
    print(f"wrote {out_dir}/index.pkl")

    gq = out_dir / "golden_queries.jsonl"
    with open(gq, "w") as fh:
        fh.writelines(json.dumps({"query": q, "relevant_term": term, "category": cat}) + "\n" for q, term, cat in GOLDEN_QUERIES)
        fh.writelines(json.dumps({"query": q, "relevant_term": term, "category": cat,
                                 "paraphrase": True}) + "\n" for q, term, cat in PARAPHRASE_QUERIES)
    print(f"wrote {gq} ({len(GOLDEN_QUERIES) + len(PARAPHRASE_QUERIES)} queries)")
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["lsa", "minilm", "merge", "all"], default="all")
    ap.add_argument("--corpus", default="data/corpus/documents.jsonl")
    ap.add_argument("--out", default="artifacts/index")
    ap.add_argument("--results", default="results/encoder_comparison.json")
    ap.add_argument("--tmp", default="results/_enc_tmp.json")
    ap.add_argument("--st-model", default="all-MiniLM-L6-v2")
    ap.add_argument("--n-components", type=int, default=256)
    args = ap.parse_args()

    if args.phase in ("lsa", "all"):
        args.tmp = "results/_enc_lsa.json"
        phase_lsa(args)
    if args.phase in ("minilm", "all"):
        args.tmp = "results/_enc_minilm.json"
        phase_minilm(args)
    if args.phase in ("merge", "all"):
        phase_merge(args)


if __name__ == "__main__":
    main()
