#!/usr/bin/env bash
# Runs on the VM from /opt/laboral-co after the workflow copies the code there.
# The workflow passes the Gemini key on stdin, so it never appears in a command line.
set -euo pipefail
cd "$(dirname "$0")/.."

domain="${1:?usage: deploy.sh <domain>  (Gemini key on stdin)}"
IFS= read -r gemini_key || true
[[ -n "$gemini_key" ]] || { echo "Gemini key missing on stdin" >&2; exit 1; }

umask 077
if [[ ! -f .env ]]; then
  # First deploy: the database password is generated once and never leaves the VM.
  echo "POSTGRES_PASSWORD=$(openssl rand -hex 24)" > .env
fi
# The admin token for the full trace list is generated on the VM too and never leaves it.
grep -q '^LABORAL_ADMIN_TOKEN=' .env || echo "LABORAL_ADMIN_TOKEN=$(openssl rand -hex 24)" >> .env
# The key and domain are rewritten on every deploy so that rotating the secret is enough.
grep -vE '^(LABORAL_GEMINI_API_KEY|DEMO_DOMAIN)=' .env > .env.new || true
{
  echo "LABORAL_GEMINI_API_KEY=$gemini_key"
  echo "DEMO_DOMAIN=$domain"
} >> .env.new
mv .env.new .env

compose=(docker compose -p laboral-co -f docker-compose.yml -f deploy/compose.demo.yml)
"${compose[@]}" up -d --build --remove-orphans
docker image prune -f > /dev/null
"${compose[@]}" ps
