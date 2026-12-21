#!/usr/bin/env bash
# Builds the server command line from the shared environment variables (see .env.example),
# translated for the selected ENGINE: llamacpp (llama-server), vllm (vllm serve) or strata
# (Strata's glimmer_serve.py behind strata_proxy.py, which adds API key, sampling defaults and the model alias).
set -euo pipefail
M=/models
ENGINE=${ENGINE:-llamacpp}

PARALLEL=${PARALLEL:-3}
# empty or "auto" = let the engine use the largest context that fits in VRAM
CTX_PER_SLOT=${CTX_PER_SLOT:-auto}
KV_TYPE=${KV_TYPE:-q8_0}
VISION=${VISION:-on}
DRAFT=${DRAFT:-on}
TEMPERATURE=${TEMPERATURE:-1.0}
TOP_P=${TOP_P:-0.95}
TOP_K=${TOP_K:-64}
ALIAS=${MODEL_ALIAS:-muse-glimmer-1.5}
EFFORT=${REASONING_EFFORT:-}

case "$EFFORT" in
  ""|low|medium|high|xhigh) ;;
  *) echo "REASONING_EFFORT must be empty, low, medium, high or xhigh (got '$EFFORT')" >&2; exit 1 ;;
esac

# ignored SETTING ENGINE [REASON]: the setting has no effect with this engine
ignored() { echo "note: $1 is ignored by $2${3:+ ($3)}"; }

run_llamacpp() {
  local args=(
    --host 0.0.0.0 --port 8080
    --alias "$ALIAS"
    -m "$M/${MODEL_FILE:-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf}"
    -ngl 999 -fa on
    --parallel "$PARALLEL"
    --cache-type-k "$KV_TYPE" --cache-type-v "$KV_TYPE"
    --jinja
    --temp "$TEMPERATURE" --top-p "$TOP_P" --top-k "$TOP_K"
    --metrics
  )
  if [[ "$CTX_PER_SLOT" == "auto" ]]; then
    # No --ctx-size: start from the model's training context and let --fit shrink it to what fits.
    # --fit cannot measure the DFlash drafter, so keep a wider margin than its 1 GB default: with 1 GB the
    # card ends up ~0.3 GB from full and decodes 6-12% slower; 2 GB gave 3 x 279K at full speed on a 3090.
    args+=(--fit on --fit-target "${FIT_MARGIN_MIB:-2048}")
  else
    args+=(--ctx-size $(( CTX_PER_SLOT * PARALLEL )))
  fi
  [[ -n "${API_KEY:-}" ]] && args+=(--api-key "$API_KEY")
  # Server-wide default reasoning effort; a request's own reasoning_effort still wins.
  [[ -n "$EFFORT" ]] && args+=(--reasoning-effort "$EFFORT")

  if [[ "$VISION" == "on" ]]; then
    args+=(--mmproj "$M/${MMPROJ_FILE:-mmproj-Muse-Glimmer-1.5-30B-INT4.gguf}"
           --image-max-tokens "${IMAGE_MAX_TOKENS:-4096}")
    # Vision encoder on CPU keeps all VRAM for weights + KV cache
    [[ "${VISION_ON_GPU:-off}" == "on" ]] || args+=(--no-mmproj-offload)
  fi

  if [[ "$DRAFT" == "on" ]]; then
    args+=(--model-draft "$M/${DRAFT_FILE:-dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf}"
           -ngld 999 --spec-type draft-dflash
           --spec-draft-n-max "${DRAFT_N_MAX:-4}")
  fi

  [[ "${KV_UNIFIED:-off}" == "on" ]] && args+=(--kv-unified)

  # Official ghcr.io image keeps the binary in /app; the optional source build puts it on PATH.
  local server=${LLAMA_SERVER:-$(command -v llama-server || echo /app/llama-server)}
  echo "engine: llama.cpp $([ -f /BUILD_INFO ] && cat /BUILD_INFO || "$server" --version 2>&1 | grep -m1 version)"
  echo "slots: $PARALLEL x $CTX_PER_SLOT tokens per slot, kv=$KV_TYPE, vision=$VISION, draft=$DRAFT, effort=${EFFORT:-model default}"
  # shellcheck disable=SC2086
  exec "$server" "${args[@]}" ${EXTRA_ARGS:-}
}

run_vllm() {
  local args=(
    "$M/${VLLM_MODEL_DIR:-int4-vllm}"
    --host 0.0.0.0 --port 8080
    --served-model-name "$ALIAS"
    --dtype bfloat16
    --max-num-seqs "$PARALLEL"
    --max-model-len "$CTX_PER_SLOT"   # "auto" = longest context that fits in the KV pool
    --max-num-batched-tokens "${VLLM_MAX_BATCHED_TOKENS:-2048}"
    --enable-prefix-caching
    --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer --enable-auto-tool-choice
    # The Muse reasoning parser never reports "reasoning ended" for normal answers, so without this
    # a json_schema response_format is silently ignored. With it, constrained requests answer without reasoning.
    --structured-outputs-config '{"enable_in_reasoning":true}'
    --override-generation-config "{\"temperature\":$TEMPERATURE,\"top_p\":$TOP_P,\"top_k\":$TOP_K}"
  )
  [[ -n "${API_KEY:-}" ]] && args+=(--api-key "$API_KEY")
  [[ -n "$EFFORT" ]] && args+=(--default-chat-template-kwargs "{\"reasoning_effort\":\"$EFFORT\"}")

  # KV pool size. Default: vLLM's profiling estimate (0.92 of VRAM) -> ~330K tokens on a 3090 driving a desktop.
  # The "extensible" KV cache that this vLLM build enables by default keeps ~2.5 GB for transient activations
  # after warmup and left only 0.3 GB (3K tokens) for KV on a 24 GB card, so it is turned off.
  if [[ -n "${VLLM_KV_CACHE_MEMORY:-}" ]]; then
    args+=(--kv-cache-memory "$VLLM_KV_CACHE_MEMORY")
  else
    args+=(--disable-extensible-kv-cache)
    [[ -n "${VLLM_GPU_UTIL:-}" ]] && args+=(--gpu-memory-utilization "$VLLM_GPU_UTIL")
  fi

  # KV_TYPE: llama.cpp names -> vLLM. Sliding-window layers stay BF16 (they are small and quality-sensitive).
  case "$KV_TYPE" in
    q8_0|fp8|fp8_e4m3) args+=(--kv-cache-dtype fp8 --kv-cache-dtype-skip-layers sliding_window) ;;
    f16|bf16|auto)     args+=(--kv-cache-dtype auto) ;;
    q4_0)              echo "note: vLLM has no 4-bit KV cache on Ampere; using fp8"
                       args+=(--kv-cache-dtype fp8 --kv-cache-dtype-skip-layers sliding_window) ;;
    *) echo "KV_TYPE '$KV_TYPE' is not supported with vLLM (use q8_0 or f16)" >&2; exit 1 ;;
  esac

  if [[ "$VISION" == "on" ]]; then
    args+=(--limit-mm-per-prompt "{\"image\":${VLLM_MAX_IMAGES:-2},\"video\":0}")
    [[ "${VISION_ON_GPU:-off}" == "on" ]] || echo "note: vLLM always runs the vision encoder on the GPU (VISION_ON_GPU is ignored)"
  else
    args+=(--limit-mm-per-prompt '{"image":0,"video":0}')
  fi

  if [[ "$DRAFT" == "on" ]]; then
    args+=(--speculative-config "{\"method\":\"dflash\",\"model\":\"$M/${VLLM_DRAFT_DIR:-int4-assistant-vllm}\",\"num_speculative_tokens\":${DRAFT_N_MAX:-7}}")
  fi

  [[ "${KV_UNIFIED:-off}" == "on" ]] && ignored KV_UNIFIED vLLM "it always shares one KV pool"
  [[ -n "${IMAGE_MAX_TOKENS:-}" && "${IMAGE_MAX_TOKENS}" != "4096" ]] && ignored IMAGE_MAX_TOKENS vLLM "llama.cpp-only"

  echo "engine: $(cat /BUILD_INFO 2>/dev/null || echo vLLM)"
  echo "max $PARALLEL streams x $CTX_PER_SLOT tokens (shared KV pool, see startup log for its size), kv=$KV_TYPE, vision=$VISION, draft=$DRAFT, effort=${EFFORT:-model default}"
  # shellcheck disable=SC2086
  exec vllm serve "${args[@]}" ${EXTRA_ARGS:-}
}

run_strata() {
  local max_ctx=65536 dir=$M/${STRATA_MODEL_DIR:-strata}
  local ctx=$max_ctx
  if [[ "$CTX_PER_SLOT" != "auto" ]]; then
    ctx=$CTX_PER_SLOT
    if (( ctx > max_ctx )); then
      echo "note: Strata supports at most $max_ctx tokens of context; CTX_PER_SLOT=$CTX_PER_SLOT clamped to $max_ctx"
      ctx=$max_ctx
    fi
  fi
  local args=(
    --model-dir "$dir"
    --runner "${STRATA_RUNNER:-/opt/strata/build/glimmer_runner}"
    --gpus 1
    --capacity "$ctx"
    --host 127.0.0.1 --port 18000
    # Strata's default is 2048 (reasoning included), which cuts off clients that send no max_tokens; 16384 is its cap.
    --max-tokens "${STRATA_MAX_TOKENS:-16384}"
    # Strata defaults to low; the other engines use the model's default (xhigh) when REASONING_EFFORT is empty.
    --reasoning-effort "${EFFORT:-xhigh}"
  )

  if [[ "$VISION" == "on" ]]; then
    # Vision encoder on CPU keeps all VRAM for weights + KV cache
    if [[ "${VISION_ON_GPU:-off}" == "on" ]]; then args+=(--vision-device gpu); else args+=(--vision-device cpu); fi
    "${STRATA_PYTHON:-/opt/strata-venv/bin/python}" -c 'import torch, torchvision' 2>/dev/null ||
      echo "note: this image was built with STRATA_VISION=off (no torch), so image requests will fail"
  else
    echo "note: VISION=off has no effect with Strata, which loads the vision encoder lazily on the first image only"
  fi

  (( PARALLEL > 1 )) && ignored PARALLEL Strata "it serves one request at a time; the others queue"
  [[ "$KV_TYPE" != "q8_0" ]] && ignored KV_TYPE Strata "it manages its own KV cache"
  [[ "${KV_UNIFIED:-off}" == "on" ]] && ignored KV_UNIFIED Strata "llama.cpp-only"
  [[ -n "${DRAFT_N_MAX:-}" ]] && ignored DRAFT_N_MAX Strata "llama.cpp/vLLM-only"
  [[ -n "${IMAGE_MAX_TOKENS:-}" && "${IMAGE_MAX_TOKENS}" != "4096" ]] && ignored IMAGE_MAX_TOKENS Strata "llama.cpp-only"
  [[ "$DRAFT" == "on" ]] || echo "note: DRAFT=off cannot be honored: Strata always runs the DFlash-2 drafter (greedy only; temperature > 0 decodes serially without speculation)"

  echo "engine: $(cat /BUILD_INFO 2>/dev/null || echo Strata)"
  echo "1 stream x $ctx tokens, vision=$VISION, draft=on (DFlash-2), effort=${EFFORT:-xhigh}, max_tokens=${STRATA_MAX_TOKENS:-16384}"

  # shellcheck disable=SC2086
  "${STRATA_PYTHON:-/opt/strata-venv/bin/python}" /opt/strata/glimmer_serve.py serve "${args[@]}" ${EXTRA_ARGS:-} &
  local server=$!
  "${STRATA_PYTHON:-/opt/strata-venv/bin/python}" /opt/strata/strata_proxy.py &
  local proxy=$!
  trap 'kill -TERM "$server" "$proxy" 2>/dev/null || true' TERM INT

  # The container must die if either process dies (or on SIGTERM, which interrupts wait with status > 128).
  local status=0
  wait -n "$server" "$proxy" || status=$?
  kill -TERM "$server" "$proxy" 2>/dev/null || true
  wait "$server" "$proxy" 2>/dev/null || true
  exit "$status"
}

case "$ENGINE" in
  llamacpp) run_llamacpp ;;
  vllm)     run_vllm ;;
  strata)   run_strata ;;
  *) echo "ENGINE must be 'llamacpp', 'vllm' or 'strata' (got '$ENGINE')" >&2; exit 1 ;;
esac
