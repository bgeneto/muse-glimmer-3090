#!/usr/bin/env bash
# Short engine comparison on one card (~8 min per config). Starts each config with docker compose (the
# user's .env is not modified; ENGINE and the drafter file are passed per run), then in one bench container:
#   t0 : temperature 0 (deterministic -> 1 run), code + prose, 1 and 3 streams, 512 tokens
#        (+ vision/tools/streamed-tools/json_schema checks only for strata and tqllm)
#   t1 : temperature 1.0, code only, 1 and 3 streams, 512 tokens
#   echo-cliff probe (llama.cpp issue #35260) and, except for llama-unsloth, a 60K-token needle
# Results: results/cmp-<config>-{t0,t1,echo,long}.json
# Usage: bench/compare_engines.sh <config>...   configs: strata tqllm llama-meta llama-unsloth vllm
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; [ -f .env ] && . ./.env; set +a
KEY=${API_KEY:-} PORT=${PORT:-8080} ALIAS=${MODEL_ALIAS:-muse-glimmer-1.5}
OVR=$(mktemp --suffix=.yaml)
trap 'rm -f "$OVR"' EXIT
cat > "$OVR" <<'EOF'
services:
  server:
    environment:
      DRAFT_FILE: ${DRAFT_FILE:-dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf}
EOF
dc() { docker compose -f compose.yaml -f "$OVR" "$@"; }
up() {  # $1 = engine, $2 = drafter file (llama.cpp)
  ENGINE=$1 DRAFT_FILE=${2:-} dc up -d --no-deps --no-build server
  until curl -fsS -H "Authorization: Bearer $KEY" "localhost:$PORT/health" >/dev/null 2>&1; do  # tqLLM: key required
    docker ps --format '{{.Names}}' | grep -q '^muse-glimmer$' || { docker logs --tail 50 muse-glimmer; exit 1; }
    sleep 5
  done
  echo "[$(date +%T)] $1 ready"
}
bench() {  # $1 = tag, $2 = extra t0 flags, $3 = run needle (1/0)
  local B="python /w/bench/bench.py --url http://localhost:$PORT/v1 --key '$KEY' --model '$ALIAS'"
  local S="$B --streams 1,3 --max-tokens 512 --long-tokens 0"
  local cmds="$S --name cmp-$1-t0 --temperature 0 $2 --out /w/results/cmp-$1-t0.json && \
    $S --name cmp-$1-t1 --temperature 1.0 --no-features --kinds code --out /w/results/cmp-$1-t1.json && \
    $B --name cmp-$1-echo --echo-probe --out /w/results/cmp-$1-echo.json"
  [ "$3" = 1 ] && cmds="$cmds && $B --name cmp-$1-long --long-tokens 60000 --only-long --out /w/results/cmp-$1-long.json"
  docker run --rm --network host -v "$PWD":/w python:3.12-slim sh -c \
    "pip install -q --root-user-action=ignore httpx jsonschema pillow && $cmds"
  echo "[$(date +%T)] $1 done"
}
down() { dc stop server; dc rm -f server; }
mkdir -p results
for c in "$@"; do
  case $c in
    strata)        up strata;                                              bench strata ""                1 ;;
    tqllm)         up tqllm;                                               bench tqllm ""                 1 ;;
    llama-meta)    up llamacpp dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf; bench llama-meta --no-features 1 ;;
    llama-unsloth) up llamacpp dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf;    bench llama-unsloth --no-features 0 ;;
    vllm)          up vllm;                                                bench vllm --no-features 1 ;;
    *) echo "unknown config '$c'" >&2; exit 1 ;;
  esac
  down
done
