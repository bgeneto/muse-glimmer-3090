#!/bin/sh
# Downloads the model files the selected ENGINE needs into /models (files already present are skipped).
set -eu
ENGINE=${ENGINE:-llamacpp}
pip install -q --root-user-action=ignore "huggingface_hub[hf_xet]>=0.34"

case "$ENGINE" in
  llamacpp)
    files="${MODEL_FILE:-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf}"
    [ "${VISION:-on}" = "on" ] && files="$files ${MMPROJ_FILE:-mmproj-Muse-Glimmer-1.5-30B-INT4.gguf}"
    # shellcheck disable=SC2086
    hf download "${GGUF_REPO:-meta-models/Muse-Glimmer-1.5-30B-GGUF}" $files --local-dir /models
    # Drafter: Unsloth's conversion of Meta's INT4 DFlash-2 (99.92% of weights exact vs 77.57% in Meta's GGUF).
    # Meta's own: DRAFT_REPO=meta-models/Muse-Glimmer-1.5-30B-GGUF DRAFT_FILE=dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
    if [ "${DRAFT:-on}" = "on" ]; then
      hf download "${DRAFT_REPO:-unsloth/Muse-Glimmer-1.5-30B-GGUF}" "${DRAFT_FILE:-dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf}" --local-dir /models
    fi
    ;;
  vllm)
    hf download "${VLLM_MODEL_REPO:-GuilhermeCBR/Muse-Glimmer-1.5-30B-INT4-vLLM}" \
      --local-dir "/models/${VLLM_MODEL_DIR:-int4-vllm}"
    if [ "${DRAFT:-on}" = "on" ]; then
      hf download "${VLLM_DRAFT_REPO:-GuilhermeCBR/Muse-Glimmer-1.5-30B-INT4-assistant-vLLM}" \
        --local-dir "/models/${VLLM_DRAFT_DIR:-int4-assistant-vllm}"
    fi
    ;;
  strata)
    # Meta's official packed INT4 weights; Strata expects <root>/packed-int4 and <root>/packed-int4-assistant.
    # It cannot run without the DFlash-2 assistant, so that one is downloaded regardless of DRAFT.
    hf download "${STRATA_MODEL_REPO:-meta-models/Muse-Glimmer-1.5-30B-INT4}" \
      --local-dir "/models/${STRATA_MODEL_DIR:-strata}/packed-int4"
    hf download "${STRATA_DRAFT_REPO:-meta-models/Muse-Glimmer-1.5-30B-INT4-assistant}" \
      --local-dir "/models/${STRATA_MODEL_DIR:-strata}/packed-int4-assistant"
    ;;
  *)
    echo "ENGINE must be 'llamacpp', 'vllm' or 'strata' (got '$ENGINE')" >&2; exit 1 ;;
esac
echo "models ready for ENGINE=$ENGINE"
