#!/usr/bin/env bash
# Sweeps DRAFT_N_MAX on llama.cpp (one server start per value) with a prod-like setup:
# 3 slots x CTX_PER_SLOT, q8_0 KV, temperature 0 (deterministic, so one run per value),
# code + prose at 1 and 3 streams, 512 output tokens. The user's .env is not modified.
# Usage: bench/tune_draft.sh "4 6 8 10 12 16"   (env: CTX_PER_SLOT, EFFORT, DRAFT_FILE, TEMP)
# Results: results/tune0-d<N>.json
set -euo pipefail
cd "$(dirname "$0")/.."
VALUES=${1:-"4 6 8 10 12 16"}
CTX=${CTX_PER_SLOT_TUNE:-262144} EFFORT=${EFFORT:-xhigh} TEMP=${TEMP:-0}
KEY=$(grep -m1 '^API_KEY=' .env 2>/dev/null | cut -d= -f2- || true)
OVR=$(mktemp --suffix=.yaml); trap 'rm -f "$OVR"' EXIT
cat > "$OVR" <<EOF
services:
  server:
    environment:
      DRAFT_N_MAX: \${DRAFT_N_MAX}
      DRAFT_FILE: \${DRAFT_FILE:-dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf}
      CTX_PER_SLOT: "$CTX"
      PARALLEL: "3"
      KV_TYPE: q8_0
      TEMPERATURE: "$TEMP"
EOF
dc() { docker compose -f compose.yaml -f "$OVR" "$@"; }
mkdir -p results
for n in $VALUES; do
  ENGINE=llamacpp DRAFT_N_MAX=$n dc up -d --no-deps --no-build --force-recreate server >/dev/null 2>&1
  until curl -fsS localhost:8080/health >/dev/null 2>&1; do
    docker ps --format '{{.Names}}' | grep -q '^muse-glimmer$' || { docker logs --tail 30 muse-glimmer; exit 1; }
    sleep 5
  done
  docker logs muse-glimmer 2>&1 | grep -m1 -o "n_max=[0-9]*" || true
  docker run --rm --network host -v "$PWD":/w python:3.12-slim sh -c \
    "pip install -q --root-user-action=ignore httpx jsonschema pillow >/dev/null 2>&1 && \
     python /w/bench/bench.py --url http://localhost:8080/v1 --key '$KEY' --model muse-glimmer-1.5 \
       --name tune0-d$n --effort $EFFORT --temperature $TEMP --no-features --streams 1,3 --max-tokens 512 \
       --long-tokens 0 --out /w/results/tune0-d$n.json >/dev/null"
  echo "[$(date +%T)] DRAFT_N_MAX=$n done"
done
dc stop server >/dev/null 2>&1; dc rm -f server >/dev/null 2>&1
