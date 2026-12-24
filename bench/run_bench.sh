#!/usr/bin/env bash
# Benchmarks the running server: features (vision, tools, json_schema), 1-3 concurrent
# streams, and a ~240K-token needle test. Usage: bench/run_bench.sh [name]
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; [ -f .env ] && . ./.env; set +a
name=${1:-local}
mkdir -p results
extra=""
[ -n "${BENCH_TEMPERATURE:-}" ] && extra="$extra --temperature $BENCH_TEMPERATURE"
[ "${ECHO_PROBE:-0}" = 1 ] && extra="$extra --echo-probe"
docker run --rm --network host -v "$PWD":/w python:3.12-slim sh -c \
  "pip install -q --root-user-action=ignore httpx jsonschema pillow && \
   python /w/bench/bench.py --url http://localhost:${PORT:-8080}/v1 --key '${API_KEY:-}' \
     --model '${MODEL_ALIAS:-muse-glimmer-1.5}' --name $name \
     --streams 1,2,${PARALLEL:-3} --long-tokens ${LONG_TOKENS:-240000} --out /w/results/$name.json$extra"
