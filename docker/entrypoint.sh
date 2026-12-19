#!/usr/bin/env bash
# Builds the llama-server command line from environment variables (see .env.example).
set -euo pipefail
M=/models

PARALLEL=${PARALLEL:-3}
CTX_PER_SLOT=${CTX_PER_SLOT:-262144}

args=(
  --host 0.0.0.0 --port 8080
  --alias "${MODEL_ALIAS:-muse-glimmer-1.5}"
  -m "$M/${MODEL_FILE:-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf}"
  -ngl 999 -fa on
  --parallel "$PARALLEL"
  --ctx-size $(( CTX_PER_SLOT * PARALLEL ))
  --cache-type-k "${KV_TYPE:-q8_0}" --cache-type-v "${KV_TYPE:-q8_0}"
  --jinja
  --temp "${TEMPERATURE:-1.0}" --top-p "${TOP_P:-0.95}" --top-k "${TOP_K:-64}"
  --metrics
)

[[ -n "${API_KEY:-}" ]] && args+=(--api-key "$API_KEY")

# Server-wide default reasoning effort; a request's own reasoning_effort still wins.
[[ -n "${REASONING_EFFORT:-}" ]] && args+=(--reasoning-effort "$REASONING_EFFORT")

if [[ "${VISION:-on}" == "on" ]]; then
  args+=(--mmproj "$M/${MMPROJ_FILE:-mmproj-Muse-Glimmer-1.5-30B-INT4.gguf}"
         --image-max-tokens "${IMAGE_MAX_TOKENS:-4096}")
  # Vision encoder on CPU keeps all VRAM for weights + KV cache
  [[ "${VISION_ON_GPU:-off}" == "on" ]] || args+=(--no-mmproj-offload)
fi

if [[ "${DRAFT:-on}" == "on" ]]; then
  args+=(--model-draft "$M/${DRAFT_FILE:-dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf}"
         -ngld 999 --spec-type draft-dflash
         --spec-draft-n-max "${DRAFT_N_MAX:-6}")
fi

[[ "${KV_UNIFIED:-off}" == "on" ]] && args+=(--kv-unified)

# Official ghcr.io image keeps the binary in /app; the optional local build puts it on PATH.
SERVER=${LLAMA_SERVER:-$(command -v llama-server || echo /app/llama-server)}
echo "llama.cpp: $([ -f /BUILD_INFO ] && cat /BUILD_INFO || "$SERVER" --version 2>&1 | grep -m1 version)"
echo "slots: $PARALLEL x $CTX_PER_SLOT tokens, kv=${KV_TYPE:-q8_0}, vision=${VISION:-on}, draft=${DRAFT:-on}, effort=${REASONING_EFFORT:-model default}"
# shellcheck disable=SC2086
exec "$SERVER" "${args[@]}" ${EXTRA_ARGS:-}
