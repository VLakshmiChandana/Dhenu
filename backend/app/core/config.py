"""Application configuration (12-factor style, env-driven)."""
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, RedisDsn, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", case_sensitive=False
    )

    # ---- app -------------------------------------------------------------
    app_name: str = "Dhenu API"
    app_version: str = "1.0.0"
    env: Literal["dev", "staging", "prod"] = "dev"
    debug: bool = True
    api_prefix: str = "/api/v1"
    # `NoDecode` stops pydantic-settings from JSON-parsing the raw env value.
    # Without it, the comma-separated form used in .env.example ("a,b") is
    # rejected as invalid JSON *before* the validator below ever runs.
    cors_origins: Annotated[list[str], NoDecode] = Field(
        default=["http://localhost:5173", "http://localhost:3000"]
    )

    # ---- infrastructure --------------------------------------------------
    # Kept as `postgres_dsn` for environment-variable compatibility, but it is a
    # plain string so that a SQLite DSN is accepted for local development and
    # tests (PostgresDsn would reject `sqlite+aiosqlite://` outright).
    postgres_dsn: str = "postgresql+asyncpg://dhenu:dhenu@localhost:5432/dhenu"
    redis_url: RedisDsn = "redis://localhost:6379/0"
    minio_endpoint: str = "localhost:9000"
    minio_access_key: str = "minioadmin"
    minio_secret_key: str = "minioadmin"
    minio_bucket: str = "dhenu-assets"

    # ---- security --------------------------------------------------------
    secret_key: str = "change-me-in-production-please-32-chars-min"
    jwt_algorithm: str = "HS256"
    access_token_ttl_min: int = 60
    refresh_token_ttl_days: int = 30

    # ---- ml --------------------------------------------------------------
    ml_dir: str = "artifacts"
    model_registry_path: str = "artifacts/registry.json"
    index_dir: str = "artifacts/index"
    corpus_path: str = "data/corpus/documents.jsonl"
    results_dir: str = "results"
    # The repository root, resolved from this file's location so every path
    # works regardless of the process's working directory.
    root_dir: str = str(Path(__file__).resolve().parents[3])
    # The backend package root.  The trained models live in `backend/artifacts`
    # (the registry, the checkpoints and the yield model), while the retrieval
    # index lives in `artifacts/index` at the repository root.  Both are
    # resolved from a fixed location so the service starts identically whether
    # it is launched from the repository root, from `backend/`, or from an
    # IDE that sets its own working directory.
    backend_dir: str = str(Path(__file__).resolve().parents[2])
    # Cross-encoder reranking is opt-in: the weights (~470 MB) must already be
    # on disk, otherwise the stage is skipped rather than downloaded mid-request.
    rag_rerank_enabled: bool = False
    disease_model_name: str = "crop_disease_mobilenetv3"
    yield_model_name: str = "yield_lgbm"
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    device: str = "auto"           # auto | cpu | cuda
    inference_batch_size: int = 8
    inference_timeout_s: float = 20.0
    abstain_threshold: float = 0.55   # below this -> route to human agronomist
    enable_tta: bool = True

    # ---- external (free, no API key required) ---------------------------
    open_meteo_url: str = "https://api.open-meteo.com/v1/forecast"
    # The forecast endpoint only serves roughly the last 92 days. Anything
    # older (a completed cropping season, for example) has to come from the
    # ERA5 archive endpoint instead.
    open_meteo_archive_url: str = "https://archive-api.open-meteo.com/v1/archive"
    open_meteo_forecast_window_days: int = 92
    s2_bucket: str = "sentinel-s2-l2a"
    s2_region: str = "us-west-2"
    s2_requestor_pays: bool = False

    # ---- telemetry -------------------------------------------------------
    log_level: str = "INFO"
    enable_metrics: bool = True
    sentry_dsn: str | None = None

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_origins(cls, v):
        if isinstance(v, str):
            return [o.strip() for o in v.split(",") if o.strip()]
        return v

    @field_validator("postgres_dsn")
    @classmethod
    def _check_dsn(cls, v: str) -> str:
        """Fail fast on a DSN we cannot actually drive."""
        allowed = ("postgres://", "postgresql://", "postgresql+", "sqlite://",
                   "sqlite+")
        if not v.startswith(allowed):
            raise ValueError(
                "database DSN must be a postgres:// or sqlite:// URL, "
                f"got {v.split('://')[0]!r}"
            )
        return v

    @property
    def is_prod(self) -> bool:
        return self.env == "prod"


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
