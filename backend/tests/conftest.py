import os
import sys
from pathlib import Path

os.environ.setdefault("ENV", "dev")
os.environ.setdefault("SECRET_KEY", "test-secret-key-32-characters-minimum-xyz")
os.environ.setdefault("POSTGRES_DSN", "postgresql+asyncpg://dhenu:dhenu@localhost:5432/dhenu_test")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379/0")

# The repo root is the parent of `backend/`.
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))


def _load_prebuilt_index():
    """Load the retrieval index into the global advisor, if it has been built.

    `scripts/build_index.py` (or `scripts/compare_encoders.py --phase merge`)
    writes `artifacts/index/`. Loading it here means the RAG-backed tests
    exercise the *real* corpus instead of a stub, and the test suite stays
    meaningful without network access.
    """
    index_dir = ROOT / "artifacts" / "index"
    if not (index_dir / "index.pkl").exists():
        return None
    from app.ml.inference.rag import load_prebuilt_index

    try:
        return load_prebuilt_index(
            str(index_dir),
            corpus_path=str(ROOT / "data" / "corpus" / "documents.jsonl"),
        )
    except Exception:  # pragma: no cover - a missing index must not fail the suite
        return None


INDEX_STATUS = _load_prebuilt_index()
