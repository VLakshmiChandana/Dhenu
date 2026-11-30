#!/usr/bin/env bash
# Build the distributable Dhenu archive.
#
# Everything that is needed to *run* the platform is included: source, trained
# model artefacts, the retrieval index, the manifests, the real corpus and the
# yield dataset. What is excluded is what can be regenerated or refetched:
#
#   frontend/node_modules      npm install
#   data/raw/plantvillage/     scripts/fetch_plantvillage_subset.py (2 GB, 8,253 photos)
#   data/yield/_raw/           scripts/prepare_yield_data.py (ERA5 chunk cache)
#   backend/.env               local dev profile - copy from .env.example
#   backend/dhenu_dev.db       local SQLite database - created by the seeder
#
# Usage: scripts/build_release_zip.sh [output.zip]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-$ROOT/dhenu-release.zip}"

cd "$ROOT"
rm -f "$OUT"

zip -q -r "$OUT" . \
  -x "frontend/node_modules/*" \
  -x "node_modules/*" \
  -x "backend/.venv/*" \
  -x ".venv/*" \
  -x "*/.venv/*" \
  -x "*.egg-info/*" \
  -x "data/raw/plantvillage/*" \
  -x "data/yield/_raw/*" \
  -x "backend/.env" \
  -x "backend/dhenu_dev.db*" \
  -x "frontend/dist/*" \
  -x "frontend/tsconfig.tsbuildinfo" \
  -x "*/__pycache__/*" \
  -x "__pycache__/*" \
  -x "*/.ruff_cache/*" \
  -x ".ruff_cache/*" \
  -x "*/.pytest_cache/*" \
  -x ".pytest_cache/*" \
  -x "*.pyc" \
  -x ".git/*" \
  -x "dhenu-release.zip" \
  -x ".drive_uploaded.txt" \
  -x ".drive_folder_map.txt"

echo "built $OUT"
ls -la "$OUT"
echo "entries: $(python3 -c "import zipfile,sys; print(len(zipfile.ZipFile(sys.argv[1]).infolist()))" "$OUT")"
