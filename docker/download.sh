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
    # Meta's packed INT4 weights, pinned to the revisions tested. glimmer_q4 reads them as they are; the conversion
    # below only hard-links the language-model shards and writes a bf16 vision shard (~3.7 GB of new disk).
    src=/models/${VLLM_SOURCE_DIR:-INT4}
    hf download "${VLLM_MODEL_REPO:-meta-models/Muse-Glimmer-1.5-30B-INT4}" \
      --revision "${VLLM_MODEL_REV:-a40eef960bfbb0afd41ced4ba1fc168f46d968bf}" --local-dir "$src"
    if [ "${DRAFT:-on}" = "on" ]; then
      hf download "${VLLM_DRAFT_REPO:-meta-models/Muse-Glimmer-1.5-30B-INT4-assistant}" \
        --revision "${VLLM_DRAFT_REV:-1966a87abdb368b106ae19d1382667ecf6d0b928}" --local-dir "$src-assistant"
    fi

    # convert.py (Cesar7220/Muse-Glimmer-1.5-30B-RTX3090, Apache-2.0), same commit as the overlay in Dockerfile.vllm.
    conv_sha=740862e94dc16d221d15cdb93c53a864371c967b7619df9d1b9963911be50d0d
    conv_url=https://raw.githubusercontent.com/Cesar7220/Muse-Glimmer-1.5-30B-RTX3090/011fabf867b1f5254286716e60ad3ad565d832e5/convert.py
    have_converter=

    # convert_dir SRC DST ACTIVATION [--assistant]
    # DST counts as done only when CONVERT_REPORT.json exists. The conversion writes into DST.partial and the
    # report last, then renames, so a failed or interrupted run never leaves something that looks done.
    convert_dir() {
      if [ -f "$2/CONVERT_REPORT.json" ]; then
        echo "already converted: $2"
        return
      fi
      if [ -z "$have_converter" ]; then
        echo "converting Meta's INT4 weights to the vLLM layout (installs torch CPU, takes a few minutes)..."
        pip install -q --root-user-action=ignore torch --index-url https://download.pytorch.org/whl/cpu
        pip install -q --root-user-action=ignore safetensors numpy
        mkdir -p /tmp/convert
        python3 - "$conv_url" "$conv_sha" /tmp/convert/convert.py <<'PY'
import hashlib, sys, urllib.request
url, want, out = sys.argv[1:4]
data = urllib.request.urlopen(url, timeout=60).read()
got = hashlib.sha256(data).hexdigest()
if got != want:
    sys.exit("convert.py checksum mismatch: expected %s, got %s" % (want, got))
open(out, "wb").write(data)
PY
        # Not convert.py's own main(): its validation step needs the GPU overlay (Triton). The conversion is
        # byte-exact hard links plus the vision dequantization, so only the report is written here.
        cat > /tmp/convert/run.py <<'PY'
import importlib.util, json, sys, time
src, dst, act = sys.argv[1:4]
spec = importlib.util.spec_from_file_location("convert", "/tmp/convert/convert.py")
conv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(conv)
t0 = time.time()
rep = (conv.convert_assistant if "--assistant" in sys.argv[4:] else conv.convert_target)(src, dst, act)
with open(dst + "/CONVERT_REPORT.json", "w") as f:
    json.dump({"convert": rep, "seconds": round(time.time() - t0, 1), "validated": False}, f, indent=2)
PY
        have_converter=1
      fi
      rm -rf "$2" "$2.partial"
      python3 /tmp/convert/run.py "$1" "$2.partial" "$3" ${4:-}
      mv "$2.partial" "$2"
    }

    convert_dir "$src" "/models/${VLLM_MODEL_DIR:-glimmer-q4}" a8
    if [ "${DRAFT:-on}" = "on" ]; then
      convert_dir "$src-assistant" "/models/${VLLM_DRAFT_DIR:-glimmer-q4-assistant}" a16 --assistant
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
  tqllm)
    # tqLLM's own TurboQuant GGUFs (TQ_XS/S/M/L) and its DFlash2 drafter conversion (Q4_0/Q8_0) from the
    # maintainer's repo; llama.cpp cannot read these files and tqLLM does not use the other engines' files.
    files="${TQLLM_MODEL_FILE:-Muse-Glimmer-1.5-30B-TQ_L.gguf}"
    [ "${DRAFT:-on}" = "on" ] && files="$files ${TQLLM_DRAFT_FILE:-Muse-Glimmer-1.5-30B-assistant-Q8_0.gguf}"
    [ "${VISION:-on}" = "on" ] && files="$files ${TQLLM_MMPROJ_FILE:-Muse-Glimmer-1.5-30B-mmproj-BF16.gguf}"
    # shellcheck disable=SC2086
    hf download "${TQLLM_REPO:-YTan2000/Muse-Glimmer-1.5-30B-TQ}" $files --local-dir "/models/${TQLLM_MODEL_DIR:-tqllm}"
    ;;
  *)
    echo "ENGINE must be 'llamacpp', 'vllm', 'strata' or 'tqllm' (got '$ENGINE')" >&2; exit 1 ;;
esac
echo "models ready for ENGINE=$ENGINE"
