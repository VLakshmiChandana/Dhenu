#!/usr/bin/env bash
# One-command bootstrap: infra up, API up, seed data.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "==> starting infrastructure"
docker compose -f infra/docker-compose.yml up -d db redis minio

echo "==> waiting for postgres"
until docker compose -f infra/docker-compose.yml exec -T db pg_isready -U dhenu -d dhenu >/dev/null 2>&1; do
  sleep 2
done

echo "==> building and starting api + worker + frontend"
docker compose -f infra/docker-compose.yml up -d --build api worker beat frontend

echo "==> seeding demo data"
docker compose -f infra/docker-compose.yml exec -T api python -m scripts.seed_demo || \
  (docker compose -f infra/docker-compose.yml exec -T api python /app/scripts/seed_demo.py)

echo
echo "API     -> http://localhost:8000/docs"
echo "App     -> http://localhost:5173"
