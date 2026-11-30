#!/usr/bin/env bash
# Reinstall the full Python environment.
#
# The sandbox was recreated at 2026-10-26 13:36 and the image reset
# site-packages to its base state, so every pip-installed package
# (torch, fastapi, lightgbm, rasterio, pytest-asyncio, ...) vanished while
# the workspace files survived. This script restores it.
#
# NOTE: never run this while a training or inference job is live - a pip
# install in flight can leave the environment half-upgraded.
set -uo pipefail

PY=${PY:-python3}
LOG=/tmp/pip_restore.log
: > "$LOG"

echo "=== 1/5 core web + data ===" | tee -a "$LOG"
"$PY" -m pip install --no-input -q \
  "fastapi==0.115.6" "uvicorn[standard]==0.34.0" "pydantic==2.10.4" \
  "pydantic-settings==2.7.0" "python-multipart==0.0.20" "email-validator==2.2.0" \
  "httpx==0.28.1" "PyJWT==2.10.1" "argon2-cffi==23.1.0" \
  "sqlalchemy[asyncio]==2.0.36" "alembic==1.14.0" "pgvector==0.3.6" \
  "aiosqlite==0.20.0" "redis==5.2.1" "celery==5.4.0" "minio==7.2.12" \
  "prometheus-client==0.21.1" "python-dateutil" "python-dotenv" \
  "sse-starlette" "websockets" "tenacity" "joblib" 2>&1 | tee -a "$LOG"

echo "=== 2/5 scientific stack ===" | tee -a "$LOG"
"$PY" -m pip install --no-input -q \
  "numpy==1.26.4" "pandas==2.2.3" "scikit-learn==1.6.0" "lightgbm==4.5.0" \
  "pillow==11.0.0" "shapely==2.0.6" "matplotlib" 2>&1 | tee -a "$LOG"

echo "=== 3/5 torch (CPU wheel index) ===" | tee -a "$LOG"
"$PY" -m pip install --no-input -q --index-url https://download.pytorch.org/whl/cpu \
  "torch==2.5.1" "torchvision==0.20.1" 2>&1 | tee -a "$LOG"

echo "=== 4/5 transformers / sentence-transformers / onnx / geo ===" | tee -a "$LOG"
"$PY" -m pip install --no-input -q \
  "transformers>=4.44" "sentence-transformers==3.3.1" "huggingface-hub" \
  "onnx" "onnxscript" "onnxruntime==1.20.1" \
  "rasterio==1.4.0" "pyproj" "mgrs" "requests" "beautifulsoup4" "lxml" 2>&1 | tee -a "$LOG"

echo "=== 5/5 dev tooling ===" | tee -a "$LOG"
"$PY" -m pip install --no-input -q \
  "pytest" "pytest-asyncio" "ruff" "mypy" "bandit" "pip-audit" 2>&1 | tee -a "$LOG"

echo "=== verify ===" | tee -a "$LOG"
"$PY" - <<'EOF' 2>&1 | tee -a "$LOG"
import importlib
mods = ["jwt","pytest_asyncio","torch","torchvision","transformers","sentence_transformers",
        "fastapi","sqlalchemy","lightgbm","sklearn","rasterio","pyproj","pandas","numpy",
        "onnx","onnxscript","onnxruntime","celery","redis","minio","boto3","prometheus_client",
        "PIL","joblib","pydantic_settings","alembic","pgvector","mg rs"]
mods = [m for m in mods if m != "mg rs"]
bad = []
for m in mods:
    try:
        importlib.import_module(m)
    except Exception as e:
        bad.append(f"{m}: {type(e).__name__}")
print("MISSING:", bad if bad else "none")
EOF
echo "DONE" | tee -a "$LOG"
