#!/bin/sh
# Downloads the model files the selected ENGINE needs into /models (files already present are skipped).
set -eu
ENGINE=${ENGINE:-llamacpp}
pip install -q --root-user-action=ignore "huggingface_hub[hf_xet]>=0.34"

case "$ENGINE" in
  llamacpp)
    files="${MODEL_FILE:-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf}"
    [ "${VISION:-on}" = "on" ] && files="$files ${MMPROJ_FILE:-mmproj-Muse-Glimmer-1.5-30B-INT4.gguf}"
    [ "${DRAFT:-on}" = "on" ] && files="$files ${DRAFT_FILE:-dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf}"
    # shellcheck disable=SC2086
    hf download "${GGUF_REPO:-meta-models/Muse-Glimmer-1.5-30B-GGUF}" $files --local-dir /models
    ;;
  vllm)
    hf download "${VLLM_MODEL_REPO:-GuilhermeCBR/Muse-Glimmer-1.5-30B-INT4-vLLM}" \
      --local-dir "/models/${VLLM_MODEL_DIR:-int4-vllm}"
    if [ "${DRAFT:-on}" = "on" ]; then
      hf download "${VLLM_DRAFT_REPO:-GuilhermeCBR/Muse-Glimmer-1.5-30B-INT4-assistant-vLLM}" \
        --local-dir "/models/${VLLM_DRAFT_DIR:-int4-assistant-vllm}"
    fi
    ;;
  *)
    echo "ENGINE must be 'llamacpp' or 'vllm' (got '$ENGINE')" >&2; exit 1 ;;
esac
echo "models ready for ENGINE=$ENGINE"
