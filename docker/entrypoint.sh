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
  # Blocked: with the vision tower loaded next to the model, 4 starts on the WSL2 test machine ended in a GPU hang
  # or a Windows crash, the last one with VRAM nearly full (README, Troubleshooting). Lift this only with a loader
  # that keeps the tower off the GPU.
  if [[ "$VISION" == "on" ]]; then
    echo "ERROR: ENGINE=vllm with VISION=on is blocked: it hung the GPU while starting (README, Troubleshooting)." >&2
    echo "In .env set VISION=off, or set ENGINE=llamacpp to keep image input, then run: docker compose up -d" >&2
    exit 1
  fi

  # DFlash-2 draft length K. The tree needs 1..15 (a step verifies K+1 <= 16 rows).
  local k=0
  if [[ "$DRAFT" == "on" ]]; then
    k=${DRAFT_N_MAX:-15}
    [[ "$k" =~ ^[0-9]+$ ]] && (( k >= 1 )) || { echo "DRAFT_N_MAX must be a number >= 1 (got '$k')" >&2; exit 1; }
    (( k > 15 )) && { echo "note: DRAFT_N_MAX=$k clamped to 15 (the verification tree holds at most 16 tokens)"; k=15; }
  fi

  local args=(
    "$M/${VLLM_MODEL_DIR:-glimmer-q4}"
    --host 0.0.0.0 --port 8080
    --served-model-name "$ALIAS"
    --tensor-parallel-size 1
    --max-num-seqs "$PARALLEL"
    --max-model-len "$CTX_PER_SLOT"   # "auto" = longest context that fits in the KV pool
    --max-num-batched-tokens "${VLLM_MAX_BATCHED_TOKENS:-1024}"
    # The tree-verification kernel and glimmer_q4 were built and tested for BF16 KV on this backend
    --attention-backend FLASH_ATTN
    --tool-call-parser muse --reasoning-parser muse --enable-auto-tool-choice
    # The Muse reasoning parser never reports "reasoning ended" for normal answers, so without this
    # a json_schema response_format is silently ignored. With it, constrained requests answer without reasoning.
    --structured-outputs-config '{"enable_in_reasoning":true}'
    --override-generation-config "{\"temperature\":$TEMPERATURE,\"top_p\":$TOP_P,\"top_k\":$TOP_K}"
  )
  [[ -n "${API_KEY:-}" ]] && args+=(--api-key "$API_KEY")
  [[ -n "$EFFORT" ]] && args+=(--default-chat-template-kwargs "{\"reasoning_effort\":\"$EFFORT\"}")

  # KV pool size. Default: this vLLM sizes the pool after warmup from the memory that is actually free,
  # capped at VLLM_GPU_UTIL of VRAM. A fixed budget (bytes) replaces both.
  if [[ -n "${VLLM_KV_CACHE_MEMORY:-}" ]]; then
    args+=(--kv-cache-memory-bytes "$VLLM_KV_CACHE_MEMORY")
  else
    args+=(--gpu-memory-utilization "${VLLM_GPU_UTIL:-0.92}")
  fi

  case "$KV_TYPE" in
    f16|bf16|auto) ;;
    *) ignored KV_TYPE vLLM "the KV cache is always BF16" ;;
  esac

  if [[ "$VISION" == "on" ]]; then
    args+=(--limit-mm-per-prompt "{\"image\":${VLLM_MAX_IMAGES:-2},\"video\":0}")
    # The bf16 vision tower is 3.6 GB. Off (default): its weights stay in host RAM and visit the GPU block by block
    # while an image is encoded (glimmer_q4/vision_offload.py); on: they stay in VRAM.
    [[ "${VISION_ON_GPU:-off}" == "on" ]] || export GLIMMER_Q4_VISION_OFFLOAD=${GLIMMER_Q4_VISION_OFFLOAD:-1}
  else
    args+=(--language-model-only)
  fi

  if [[ "$DRAFT" == "on" ]]; then
    args+=(--speculative-config "{\"method\":\"dflash\",\"model\":\"$M/${VLLM_DRAFT_DIR:-glimmer-q4-assistant}\",\"num_speculative_tokens\":$k,\"kv_cache_dtype\":\"bfloat16\"}")
  fi

  # CUDA graphs only for the batch shapes that occur: 1 token, or n requests x (K+1) tokens (K=0 without a drafter).
  local n sizes="1" reqs="1"
  for (( n = 1; n <= PARALLEL; n++ )); do
    (( n * (k + 1) > 1 )) && sizes+=,$(( n * (k + 1) ))
    (( n > 1 )) && reqs+=,$n
  done
  args+=(--compilation-config "{\"prefill_cudagraph_capture_token_sizes\":[$sizes],\"decode_cudagraph_capture_request_sizes\":[$reqs]}")

  # glimmer_q4 (quantization plugin) and tree verification are configured through the environment; .env can override.
  export GLIMMER_Q4_ACT=${GLIMMER_Q4_ACT:-a8}
  export GLIMMER_Q4_GLOBAL_AMAX=${GLIMMER_Q4_GLOBAL_AMAX:-0}
  export GLIMMER_Q4_TP1_TUNED=${GLIMMER_Q4_TP1_TUNED:-1}
  (( PARALLEL > 1 )) && export GLIMMER_Q4_TP1_MULTI=${GLIMMER_Q4_TP1_MULTI:-1}
  if [[ "$DRAFT" == "on" && "${VLLM_TREE:-on}" != "off" ]]; then
    export GLIMMER_Q4_TREE=${GLIMMER_Q4_TREE:-1}
  fi

  [[ "${KV_UNIFIED:-off}" == "on" ]] && ignored KV_UNIFIED vLLM "it always shares one KV pool"
  [[ -n "${IMAGE_MAX_TOKENS:-}" && "${IMAGE_MAX_TOKENS}" != "4096" ]] && ignored IMAGE_MAX_TOKENS vLLM "llama.cpp-only"

  echo "engine: $(cat /BUILD_INFO 2>/dev/null || echo vLLM)"
  echo "max $PARALLEL streams x $CTX_PER_SLOT tokens (shared KV pool, see startup log for its size), kv=bf16, vision=$VISION, draft=$DRAFT$([[ "$DRAFT" == "on" ]] && echo " (K=$k, tree=${GLIMMER_Q4_TREE:-0})"), effort=${EFFORT:-model default}"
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
  [[ "$DRAFT" == "on" ]] || echo "note: DRAFT=off cannot be honored: Strata always runs the DFlash-2 drafter"

  # Sampled speculation (docker/strata_sampling.patch): temperature > 0 keeps DFlash-2 on when 1 <= top_k <= 256.
  # STRATA_SAMPLE_SPEC=off sends everything with temperature > 0 down the serial path (A/B tests; about half the speed).
  case "${STRATA_SAMPLE_SPEC:-on}" in
    on) ;;
    off) export GLIMMER_SAMPLE_SPEC=0
         echo "note: STRATA_SAMPLE_SPEC=off: requests with temperature > 0 decode serially, at about half the speed" ;;
    *) echo "STRATA_SAMPLE_SPEC must be on or off (got '${STRATA_SAMPLE_SPEC}')" >&2; exit 1 ;;
  esac
  # The proxy applies TEMPERATURE/TOP_P/TOP_K to requests that omit them; a request that sets its own top_k wins.
  if [[ "${STRATA_SAMPLE_SPEC:-on}" == "on" ]] && awk -v t="$TEMPERATURE" 'BEGIN{exit !(t+0 > 0)}'; then
    if ! [[ "$TOP_K" =~ ^[0-9]+$ ]] || (( TOP_K < 1 || TOP_K > 256 )); then
      echo "note: TOP_K='$TOP_K' is outside 1..256, so requests that rely on the server-side defaults (temperature $TEMPERATURE) decode serially at about half the speed; set TOP_K to 1..256 to keep DFlash-2 on"
    fi
  fi

  echo "engine: $(cat /BUILD_INFO 2>/dev/null || echo Strata)"
  echo "1 stream x $ctx tokens, vision=$VISION, draft=on (DFlash-2, sampled speculation ${STRATA_SAMPLE_SPEC:-on}), effort=${EFFORT:-xhigh}, max_tokens=${STRATA_MAX_TOKENS:-16384}"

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

run_tqllm() {
  local dir=$M/${TQLLM_MODEL_DIR:-tqllm}
  local args=(
    --model "$dir/${TQLLM_MODEL_FILE:-Muse-Glimmer-1.5-30B-TQ_L.gguf}"
    --host 0.0.0.0 --port 8080
    --name "$ALIAS"
    # tqLLM 3.5.0 serves Muse with one slot only (it says "Muse runs one slot (--np 1)" and the other requests queue)
    --np 1
    # tqserve's own default is reasoning off; the other engines think by default (Muse's template default).
    --reasoning on
    --temp "$TEMPERATURE" --top-p "$TOP_P" --top-k "$TOP_K"
    # tqserve's default output cap (thinking included) is 32768; the request's max_tokens wins when smaller.
    --max-tokens "${TQLLM_MAX_TOKENS:-32768}"
  )
  # One slot, so --context is that request's context. auto = TQLLM_AUTO_CTX (65536, the tested value); tqserve's memory
  # fit shortens it if it does not fit, and KV is kept on the GPU (no slow KV-in-RAM tail).
  local ctx=$CTX_PER_SLOT
  [[ "$ctx" == "auto" ]] && ctx=${TQLLM_AUTO_CTX:-65536}
  args+=(--context "$ctx" --kv-host 0)
  (( PARALLEL > 1 )) && ignored PARALLEL tqLLM "it serves Muse one request at a time; the others queue"
  [[ -n "${TQLLM_FIT_MARGIN_MIB:-}" ]] && args+=(-fitt "$TQLLM_FIT_MARGIN_MIB")

  # KV_TYPE: llama.cpp names, which tqserve accepts too; f16 -> its BF16 default.
  case "$KV_TYPE" in
    q8_0|q4_0) args+=(-ctk "$KV_TYPE" -ctv "$KV_TYPE") ;;
    f16|bf16)  args+=(--kv bf16) ;;
    *) echo "KV_TYPE '$KV_TYPE' is not supported with tqLLM (use q8_0, q4_0 or f16)" >&2; exit 1 ;;
  esac

  [[ -n "${API_KEY:-}" ]] && args+=(--api-key "$API_KEY")
  # --reasoning-effort takes low|medium|xhigh only; "high" goes to the template directly.
  case "$EFFORT" in
    "") ;;
    high) args+=(--chat-template-kwargs '{"reasoning_effort":"high"}') ;;
    *)    args+=(--reasoning-effort "$EFFORT") ;;
  esac

  if [[ "$VISION" == "on" ]]; then
    args+=(--mmproj "$dir/${TQLLM_MMPROJ_FILE:-Muse-Glimmer-1.5-30B-mmproj-BF16.gguf}"
           --image-max-tokens "${IMAGE_MAX_TOKENS:-4096}")
    [[ "${VISION_ON_GPU:-off}" == "on" ]] && ignored VISION_ON_GPU tqLLM "it places the vision encoder itself"
  fi

  if [[ "$DRAFT" == "on" ]]; then
    args+=(-md "$dir/${TQLLM_DRAFT_FILE:-Muse-Glimmer-1.5-30B-assistant-Q8_0.gguf}")
    [[ -n "${DRAFT_N_MAX:-}" ]] && args+=(--draft-max "$DRAFT_N_MAX")
  fi

  [[ "${KV_UNIFIED:-off}" == "on" ]] && ignored KV_UNIFIED tqLLM "llama.cpp-only"

  echo "engine: $(cat /BUILD_INFO 2>/dev/null || echo tqLLM) ($(tqserve --version 2>&1 | head -1))"
  echo "1 stream x $ctx tokens, kv=$KV_TYPE, vision=$VISION, draft=$DRAFT, effort=${EFFORT:-model default}"
  # shellcheck disable=SC2086
  exec tqserve "${args[@]}" ${EXTRA_ARGS:-}
}

case "$ENGINE" in
  llamacpp) run_llamacpp ;;
  vllm)     run_vllm ;;
  strata)   run_strata ;;
  tqllm)    run_tqllm ;;
  *) echo "ENGINE must be 'llamacpp', 'vllm', 'strata' or 'tqllm' (got '$ENGINE')" >&2; exit 1 ;;
esac
