"""Tests for the seeding script and the prebuilt retrieval index loader."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))


# --------------------------------------------------------------------------- #
# seeding
# --------------------------------------------------------------------------- #
def test_seed_populates_a_fresh_database_and_is_idempotent(tmp_path):
    """Seeding must create a complete, re-runnable dataset."""
    from scripts.seed import seed

    db = tmp_path / "seed.db"
    dsn = f"sqlite+aiosqlite:///{db}"

    asyncio.run(seed(reset=True, dsn=dsn))

    import sqlite3

    conn = sqlite3.connect(db)
    try:
        counts = {
            t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            for t in ("schemes", "users", "farmers", "fields", "ndvi_points", "soil_samples")
        }
    finally:
        conn.close()

    assert counts["schemes"] >= 6
    assert counts["users"] >= 3
    assert counts["farmers"] >= 3
    assert counts["fields"] >= 3
    assert counts["ndvi_points"] == 10        # the real Sentinel-2 series
    assert counts["soil_samples"] == 1

    # A second run must not duplicate anything.
    asyncio.run(seed(reset=False, dsn=dsn))
    conn = sqlite3.connect(db)
    try:
        again = conn.execute("SELECT COUNT(*) FROM schemes").fetchone()[0]
        ndvi = conn.execute("SELECT COUNT(*) FROM ndvi_points").fetchone()[0]
    finally:
        conn.close()
    assert again == counts["schemes"]
    assert ndvi == counts["ndvi_points"]


def test_scheme_rules_are_valid_and_have_reasons():
    """Every eligibility rule must carry a human-readable reason."""
    from scripts.seed import SCHEMES

    for scheme in SCHEMES:
        assert scheme["code"] and scheme["name"]
        rules = scheme["eligibility_rules"]["all"]
        assert rules, f"{scheme['code']} has no rules"
        for rule in rules:
            assert "field" in rule and "op" in rule
            assert rule.get("reason"), f"{scheme['code']} has a rule without a reason"
            assert rule["field"]


# --------------------------------------------------------------------------- #
# the prebuilt retrieval index
# --------------------------------------------------------------------------- #
INDEX_DIR = ROOT / "artifacts" / "index"


@pytest.mark.skipif(not (INDEX_DIR / "index.pkl").exists(),
                    reason="retrieval index not built yet")
def test_prebuilt_index_loads_and_answers_a_real_question():
    from app.ml.inference.rag import load_prebuilt_index

    status = load_prebuilt_index(
        str(INDEX_DIR),
        corpus_path=str(ROOT / "data" / "corpus" / "documents.jsonl"),
    )
    assert status["loaded"], status
    assert status["chunks"] > 100

    from app.ml.inference.rag import rag

    hits = rag.index.search("How much mancozeb should I mix per litre for leaf spot?", top_k=5)
    assert hits
    text = " ".join(h.chunk.text.lower() for h in hits)
    assert "mancozeb" in text


@pytest.mark.skipif(not (INDEX_DIR / "index.pkl").exists(),
                    reason="retrieval index not built yet")
def test_index_loads_without_a_persisted_encoder_artifact(tmp_path):
    """The encoder is a deterministic function of the corpus, so the index
    must still load if the binary encoder artefact is missing."""
    from app.ml.inference.rag import load_prebuilt_index

    status = load_prebuilt_index(
        str(INDEX_DIR),
        encoder_path=str(tmp_path / "does-not-exist.pkl"),
        corpus_path=str(ROOT / "data" / "corpus" / "documents.jsonl"),
    )
    assert status["loaded"], status


def test_reranker_never_downloads_in_the_request_path():
    """A query must never trigger a model download.

    The cross-encoder is ~470 MB; if `search()` pulled it over the network the
    first farmer query would take minutes. It is opt-in and local-only.
    """
    from app.ml.inference.rag import HybridIndex

    index = HybridIndex(encoder=None)
    index.chunks = []
    assert index.enable_rerank is False
    # With reranking disabled the stage is a no-op - no import, no download.
    assert index.rerank("q", []) == []


def test_load_prebuilt_index_reports_a_missing_index(tmp_path):
    from app.ml.inference.rag import load_prebuilt_index

    status = load_prebuilt_index(str(tmp_path / "nope"))
    assert status["loaded"] is False
    assert "missing" in status.get("reason", "")
