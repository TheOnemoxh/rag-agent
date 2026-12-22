#!/usr/bin/env bash
# Smoke test for the docker compose stack: the web container proxies the API, the corpus
# is loaded, and a question streams back an answer that cites a real article.
set -euo pipefail

BASE=${BASE:-http://localhost:8080}
DEADLINE=$((SECONDS + ${TIMEOUT:-180}))

until curl -fsS "$BASE/api/meta" >/dev/null 2>&1; do
  ((SECONDS < DEADLINE)) || { echo "the API never answered through the web proxy"; exit 1; }
  sleep 3
done

articles=$(curl -fsS "$BASE/api/meta" | python3 -c 'import json,sys; print(sum(json.load(sys.stdin)["corpus"].values()))')
echo "articles loaded: $articles"
((articles > 100)) || { echo "the corpus looks empty"; exit 1; }

stream=$(curl -fsS -N -H 'Content-Type: application/json' \
  -d '{"question":"¿Cuántos días de vacaciones remuneradas corresponden por año trabajado?"}' \
  "$BASE/api/chat")
grep -q '^event: done' <<<"$stream" || { echo "the answer stream never finished"; echo "$stream" | tail -20; exit 1; }
grep -q '"CST-186"' <<<"$stream" || { echo "expected the answer to cite art. 186 CST"; echo "$stream" | tail -20; exit 1; }
echo "answer streamed and cited art. 186 CST"

curl -fsS "$BASE/api/articles/CST-186" | python3 -c 'import json,sys; a=json.load(sys.stdin); assert "quince" in a["text"].lower(), a'
echo "article text served"
