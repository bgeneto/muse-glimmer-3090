# Muse Glimmer 1.5 30B on a single RTX 3090

A self-contained Docker setup that serves Meta's **Muse Glimmer 1.5 30B** on one 24 GB RTX 3090 with:

- **3 concurrent streams**, context sized automatically to the free VRAM by default
- **Vision** (image input); the encoder runs on the CPU, so it costs no VRAM. **Blocked with `ENGINE=vllm`**, where it hung the GPU at startup ([Troubleshooting](#troubleshooting))
- **Tool calling** (parallel calls + tool-result round trip)
- **Structured output** (strict `json_schema`, grammar-enforced)
- **DFlash-2 speculative decoding** with Meta's drafter, also at temperature > 0
- **~77-80 tok/s single stream and ~140-150 tok/s aggregate with 3 streams** in everyday use (temperature 1, `reasoning_effort: xhigh`, answers of up to 2048 tokens), on a power-limited 262.5 W card; see [Measurements](#measurements-with-everyday-settings-2026-12-22)
- OpenAI-compatible API with an API key

**The default is `ENGINE=llamacpp`**: llama.cpp with Meta's official INT4 (QAT) Q4_K GGUF. It is not the fastest engine here, but it is the one that passed every feature check (vision, tool calls, JSON schema) and never hung the GPU. Three more engines are available through the same `.env`: `ENGINE=vllm` (vLLM with Cesar7220's `glimmer_q4` overlay and our tree verification of the draft; about 20-40% faster with one stream, but without vision, and the test machine's GPU was reset or hung six times with it, see [Troubleshooting](#troubleshooting)), `ENGINE=strata` (a hand-written sm_86 CUDA engine, patched to keep speculation on at temperature > 0; one request at a time, up to 64K context, no JSON schema) and `ENGINE=tqllm` (a C++/CUDA server with its maintainer's TurboQuant GGUFs; one request at a time, no working tool calls or JSON schema in 3.5.0). The rest of `.env` stays the same (except `VISION=off` for vLLM) and is translated for each engine; see [Choosing the engine](#choosing-the-engine-vllm-llamacpp-strata-or-tqllm).

## Quick start

```bash
git clone https://github.com/bgeneto/muse-glimmer-3090.git
cd muse-glimmer-3090
cp .env.example .env        # set API_KEY, and anything else you want to change
docker compose up -d        # downloads the models and the engine image on first run
docker compose logs -f server  # llama.cpp: "server is listening"; vLLM: "Application startup complete"
```

The first start downloads ~19 GB. To switch engines, change `ENGINE` in `.env` (for vLLM also set `VISION=off`) and run `docker compose up -d` again. The first start with vLLM downloads Meta's INT4 weights and converts them locally (hard links plus a ~4 GB bf16 vision shard; a few minutes), then builds the image. Each engine gets its own image tag (`muse-glimmer:vllm`, `muse-glimmer:llamacpp`, `muse-glimmer:strata`, `muse-glimmer:tqllm`) and its own model files, so switching back and forth downloads and builds nothing new after the first time. The image "build" only adds files to a prebuilt engine image (for vLLM: the `glimmer_q4` overlay and our tree-verification files), so it takes seconds; Strata is the exception and is compiled from source. tqLLM compiles nothing either: its image is the maintainer's prebuilt `ytan2000/tqllm:3.5.0`, used as is.

If you already have a `muse-glimmer:vllm` image from an earlier version of this repo, run `docker compose up -d --build` once: the vLLM engine is a different build now.

Requirements: Linux or WSL2, a recent NVIDIA driver (CUDA 12.8+), Docker with the NVIDIA Container Toolkit, ~25 GB of disk. Nothing is compiled except with `ENGINE=strata`, which is built from source: vLLM is a `vllm/vllm-openai` image pinned by digest plus the overlay; llama.cpp is the official prebuilt `ghcr.io/ggml-org/llama.cpp:server-cuda` image, pinned to the benchmarked build (b13499); tqLLM is `ytan2000/tqllm:3.5.0` (CUDA 13).

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer $API_KEY" -H "Content-Type: application/json" \
  -d '{"model":"muse-glimmer-1.5","reasoning_effort":"high",
       "messages":[{"role":"user","content":"Write a binary search in Rust."}]}'
```

- Base URL: `http://HOST:8080/v1` · model name: `muse-glimmer-1.5` (`MODEL_ALIAS`)
- Reasoning: `reasoning_effort` = `low` | `medium` | `high` | `xhigh` (model default `xhigh`). Use `high`/`xhigh` for coding and agents, `low` for snappy replies.
- Images: standard OpenAI `image_url` content parts (data URIs work).
- Metrics: `http://HOST:8080/metrics` (Prometheus, llama.cpp and vLLM); llama.cpp also has `/slots`.

## Configuration (`.env`)

All engines read the same variables. Where an engine has no equivalent, the variable is ignored and the startup log says so.

| Variable | Default | What it does |
|---|---|---|
| `ENGINE` | `llamacpp` | Inference engine: `llamacpp`, `vllm`, `strata` or `tqllm`. The only setting needed to switch, except that `vllm` also needs `VISION=off` |
| `API_KEY` | `change-me` | Bearer key; empty disables auth |
| `PORT` / `BIND_ADDR` | `8080` / `0.0.0.0` | Published port / interface (`127.0.0.1` = local only) |
| `PARALLEL` | `3` | Concurrent streams (llama.cpp slots; vLLM `--max-num-seqs`; tqLLM 3.5.0 also serves Muse one request at a time). Strata and tqLLM ignore it: one request at a time, the others queue |
| `CTX_PER_SLOT` | `auto` | Max context per stream. `auto` = the largest that fits in VRAM (llama.cpp: `--fit on` without `--ctx-size`, total split across slots, 3 × 279K on the test card; vLLM: `--max-model-len auto` over its BF16 KV pool; the size is logged at startup). A number fixes it: llama.cpp then reserves `PARALLEL × CTX_PER_SLOT`, vLLM uses it as `--max-model-len` with one shared pool. The benchmarks used `262144`. Strata: `auto` = 65536, any number is clamped to 65536. tqLLM: `auto` = `TQLLM_AUTO_CTX` (65536); a number is used as is (tqserve's memory fit shortens it if it does not fit) |
| `FIT_MARGIN_MIB` | `2048` | llama.cpp with `CTX_PER_SLOT=auto`: VRAM left free (`--fit-target`). With llama.cpp's 1 GB default the card ended up ~0.3 GB from full (the fit can't measure the drafter) and decoded 6–12% slower; 2 GB gave 3 × 279K tokens at full speed |
| `KV_TYPE` | `q8_0` | KV cache type: `q8_0`, `f16`, `q4_0` (llama.cpp and tqLLM; tqLLM maps `f16` to bf16). vLLM ignores it: its KV cache is always BF16, which the tree-verification kernel needs. Strata ignores it too (own KV cache) |
| `KV_UNIFIED` | `off` | llama.cpp: `on` = one shared KV pool and prompt sharing between slots (vLLM always works this way). Ignored by Strata and tqLLM |
| `VISION` | `on` | Load the vision encoder. Set `off` for vLLM, which refuses to start with `on` ([Troubleshooting](#troubleshooting)) |
| `VISION_ON_GPU` | `off` | llama.cpp: `on` = faster image encoding but ~1.7 GB VRAM; won't fit with 3 × 256K. vLLM: `off` keeps the vision tower's weights in host RAM and copies them to the GPU block by block for each image (~0 VRAM, about 0.25 s more per image); `on` keeps them in VRAM (~3.6 GB less for the KV cache). Strata: `on` puts the encoder on the GPU. Ignored by tqLLM (it places the encoder itself) |
| `IMAGE_MAX_TOKENS` | `4096` | llama.cpp: max tokens per image (llama.cpp and tqLLM; ignored by vLLM and Strata) |
| `VLLM_MAX_IMAGES` | `2` | vLLM: max images per request |
| `REASONING_EFFORT` | empty | Default effort for requests that don't send one (`low`…`xhigh`); empty = model default, `xhigh` for Glimmer 1.5. A request's own `reasoning_effort` wins. Strata's own default is `low`, so with an empty value the server passes `xhigh` explicitly. tqLLM: reasoning is switched on (its own default is off); `low`/`medium`/`xhigh` use `--reasoning-effort`, `high` goes through the chat-template kwargs |
| `DRAFT` / `DRAFT_N_MAX` | `on` / engine default | DFlash-2 drafter and max drafted tokens per step; empty = 4 on llama.cpp, 15 on vLLM (its maximum: the tree holds 16 tokens per step), 7 on tqLLM. tqLLM's drafter is its own DFlash2 GGUF (`TQLLM_DRAFT_FILE`). Strata always runs DFlash-2 (`DRAFT=off` cannot be honored) and ignores `DRAFT_N_MAX`. llama.cpp drafter file: `DRAFT_REPO` / `DRAFT_FILE`, default Unsloth's `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`; Meta's is `meta-models/Muse-Glimmer-1.5-30B-GGUF` / `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` |
| `TEMPERATURE` / `TOP_P` / `TOP_K` | `1.0` / `0.95` / `64` | Server-side default sampling (Meta's recommendation); requests can override |
| `GPU_ID` | `0` | GPU to use |
| `MODELS_DIR` | `./models` | Where the model files live (each engine downloads its own) |
| `CACHE_DIR` | `./cache` | vLLM compile cache; makes restarts faster |
| `LLAMA_IMAGE` | `ghcr.io/ggml-org/llama.cpp:server-cuda-b13499` | Prebuilt llama.cpp image; use `…:server-cuda` for the latest build (then `docker compose up -d --build`) |
| `STRATA_MODEL_DIR` | `strata` | Strata: model subdirectory under `MODELS_DIR` (Meta's INT4 and INT4-assistant safetensors) |
| `STRATA_MAX_TOKENS` | `16384` | Strata: max output tokens per request, reasoning included (Strata's cap). Its own default of 2048 would truncate clients that send no `max_tokens`; prompt + `max_tokens` + 16 must fit in the 64K context |
| `STRATA_SAMPLE_SPEC` | `on` | Strata: keep DFlash-2 on for requests with temperature > 0 (our patch, `1 <= top_k <= 256`; the server-side `TOP_K` counts, a request's own `top_k` wins). Other requests, and `off`, decode serially at about half the speed |
| `STRATA_VISION` | `on` | Strata, build arg: `off` leaves torch out of the image (~5 GB smaller; image requests fail). Applies when the image is built |
| `TQLLM_IMAGE` | `ytan2000/tqllm:3.5.0` | tqLLM image, used as is (the upstream compose.yaml still defaults to an old 1.9.0 image, hence the pin) |
| `TQLLM_REPO` | `YTan2000/Muse-Glimmer-1.5-30B-TQ` | tqLLM: Hugging Face repo with its weights, drafter and vision projector |
| `TQLLM_MODEL_DIR` | `tqllm` | tqLLM: model subdirectory under `MODELS_DIR`. These GGUFs are not readable by llama.cpp and vice versa |
| `TQLLM_MODEL_FILE` | `Muse-Glimmer-1.5-30B-TQ_L.gguf` | tqLLM: weights. TQ_L 15.1 GB (default), `…-TQ_M.gguf` 12.5 GB, `…-TQ_S.gguf` 12.0 GB, `…-TQ_XS.gguf` 11.8 GB |
| `TQLLM_DRAFT_FILE` | `Muse-Glimmer-1.5-30B-assistant-Q8_0.gguf` | tqLLM: DFlash2 drafter, Q8_0 2.9 GB or `…-assistant-Q4_0.gguf` 1.6 GB |
| `TQLLM_MMPROJ_FILE` | `Muse-Glimmer-1.5-30B-mmproj-BF16.gguf` | tqLLM: vision projector (BF16, 3.8 GB) |
| `TQLLM_MAX_TOKENS` | `32768` | tqLLM: max output tokens per request, reasoning included (`--max-tokens`; a request's `max_tokens` wins when smaller) |
| `TQLLM_AUTO_CTX` | `65536` | tqLLM: context used when `CTX_PER_SLOT=auto` (the tested value: 19.8 GB VRAM with vision, drafter and q8_0 KV) |
| `TQLLM_FIT_MARGIN_MIB` | — | tqLLM: VRAM left free by the fit (`-fitt`); empty = tqserve's default, 768 MiB (256 under WSL) |
| `VLLM_TREE` | `on` | vLLM: the drafter proposes a tree instead of a chain (more tokens accepted per step, same output distribution at any temperature); `off` = plain chain. Off automatically with `DRAFT=off`. Requests with structured output, penalties or logprobs always use the chain |
| `VLLM_GPU_UTIL` | — (0.92) | vLLM: fraction of VRAM it may use; the KV pool gets what is left after weights, activations and CUDA graphs |
| `VLLM_KV_CACHE_MEMORY` | — | vLLM: fixed KV budget in bytes instead (`3200000000` is an example); replaces `VLLM_GPU_UTIL` |
| `VLLM_MAX_BATCHED_TOKENS` | `1024` | vLLM prefill chunk; larger is slightly faster but needs more activation memory |
| `VLLM_MODEL_REPO` / `VLLM_MODEL_REV`, `VLLM_DRAFT_REPO` / `VLLM_DRAFT_REV` | Meta's INT4 and INT4-assistant, pinned revisions | vLLM: weights to download. Changing a revision needs the converted directories deleted so they are rebuilt |
| `VLLM_SOURCE_DIR` / `VLLM_MODEL_DIR` / `VLLM_DRAFT_DIR` | `INT4` / `glimmer-q4` / `glimmer-q4-assistant` | vLLM: directories under `MODELS_DIR` for Meta's download (the drafter in `<source>-assistant`) and the converted weights |
| `EXTRA_ARGS` | — | Appended verbatim to `llama-server` / `vllm serve` / `tqserve` |

**VRAM budget** with llama.cpp and a fixed context (peak, including ~0.9 GB used by the Windows desktop on this machine): 3 × 256K → **24.2 GB of 24.6 GB**; 2 × 256K → 22.3 GB. With `CTX_PER_SLOT=auto` each engine checks the free VRAM at startup and logs the context it picked (llama.cpp: `n_ctx`/`n_ctx_seq`; vLLM: "GPU KV cache size" and the fitted max model length). If a fixed value gives out-of-memory errors (for example, a monitor on the same card), lower it or go back to `auto`.

## Choosing the engine: vLLM, llama.cpp, Strata or tqLLM

| | `ENGINE=vllm` | `ENGINE=llamacpp` (default) | `ENGINE=strata` | `ENGINE=tqllm` |
|---|---|---|---|---|
| Model files | Meta's INT4 safetensors `meta-models/Muse-Glimmer-1.5-30B-INT4` + `-INT4-assistant` (~17 GB), converted locally into `glimmer-q4` and `glimmer-q4-assistant` (hard links + a ~4 GB bf16 vision shard) | Meta's INT4 Q4_K GGUF + mmproj + Unsloth's DFlash-2 GGUF (~19 GB) | Meta's original packed INT4 safetensors, `meta-models/Muse-Glimmer-1.5-30B-INT4` + `-INT4-assistant` (~17 GB) | [YTan2000/Muse-Glimmer-1.5-30B-TQ](https://huggingface.co/YTan2000/Muse-Glimmer-1.5-30B-TQ): the maintainer's TurboQuant GGUF (TQ_L 15.1 GB) + DFlash2 drafter (Q8_0 2.9 GB) + vision projector (BF16 3.8 GB) (~22 GB) |
| Context with `CTX_PER_SLOT=auto` (test card) | One shared KV pool (BF16), size logged at startup; one request can use all of it, 3 streams share it. 3 slots with a 60K prompt tested | 3 slots × 279K tokens (837K total, q8_0 KV) | 1 request at a time, up to 65,536 tokens | 1 request at a time (others queue), 65,536 tokens (tested) |
| Code / prose, 1 stream, tok/s ¹ | 98.8-104.5 / 97.6-112.4 | 76.6 / 80.0 | 79.6-82.5 / 85.1-88.5 | not measured ³ (maintainer claims 273.9 on short greedy code ²) |
| Code / prose, 3 streams, aggregate tok/s ¹ | 152-159 / 170-196 | 140.7 / 149.6 | one request at a time, the others queue | not measured (one request at a time) |
| 60K-token needle: prefill · decode at that depth | 1,622-1,635 · 125-128 tok/s | 1,068 · 91 tok/s ⁴ | 988 · 95 tok/s ⁴ | 1,330 · 19 tok/s ⁴ |
| Vision · tools · JSON schema | blocked · ✅ ✅ (JSON-schema requests answer without reasoning) | ✅ ✅ ✅ | not tested · ✅ · ❌ (400) ⁴ | ✅ · ❌ · ❌ (not enforced) ⁴ |
| Vision encoder | Blocked ([Troubleshooting](#troubleshooting)) | CPU (0 VRAM) | CPU, loaded on the first image (needs `STRATA_VISION=on`) | Placed by tqserve (`VISION_ON_GPU` ignored) |
| Maturity | Pinned vLLM image + a community overlay (Cesar7220, commit `011fabf`) + our tree-verification code | Official release image | Built from source at a pinned upstream commit plus our sampling patch, behind a small proxy | Maintainer's prebuilt image (3.5.0), used as is; C++/CUDA engine with its own GGUF format |

¹ Temperature 1, `reasoning_effort: xhigh`, 6 answers of up to 2048 tokens per kind, one RTX 3090 at 262.5 W, 64K context; details, runs and the other engines in [Measurements](#measurements-with-everyday-settings-2026-12-22). ² Published by the tqLLM maintainer on a single RTX 3090, greedy (temperature 0), 1 stream, TQ_L + DFlash2 Q8_0, 32K BF16 KV, 19,865 MiB peak VRAM; with the vision projector loaded at 8K context code decode was 112-156 tok/s. Not our measurement. ³ The only tqLLM runs are the short tests of 2026-12-21: 28 tok/s at temperature 1.0 (no speculation), see [tqLLM 3.5.0](#tqllm-350-2026-12-21). ⁴ Measured 2026-12-21 with `reasoning_effort: low` and 512 output tokens (llama.cpp with Meta's drafter), see [Engine comparison](#engine-comparison-2026-12-21-llamacpp-vs-strata-and-meta-vs-unsloth-drafter) and the tqLLM section; Strata was built without vision for that run, so vision is untested, and its numbers there are upstream's (before the sampling patch).

Pick **llama.cpp** (the default) for a server that has to stay up: it has vision, tool calls and JSON schema, holds up to 3 × 279K tokens at once and never hung the GPU here. Pick **vLLM** only if decode speed matters more than stability and image input: it is the fastest here with one stream and also ahead with 3 streams, but read [Troubleshooting](#troubleshooting) first. **Strata** is an alternative for one user at a time with contexts up to 64K and no JSON schema; with the sampling patch it keeps its speed at temperature 1. Skip **tqLLM 3.5.0** for now: on this card it was about half as fast as llama.cpp, serves one request at a time and has no tool calls or JSON schema (see [tqLLM 3.5.0](#tqllm-350-2026-12-21)).

Notes on the vLLM setup:

- The image is `vllm/vllm-openai` pinned by digest ([`docker/Dockerfile.vllm`](docker/Dockerfile.vllm)). On top of it the build copies the `glimmer_q4` overlay of [Cesar7220/Muse-Glimmer-1.5-30B-RTX3090](https://github.com/Cesar7220/Muse-Glimmer-1.5-30B-RTX3090) at commit `011fabf` (Apache-2.0: INT4 weights with INT8 activations, sm_86 Triton kernels) and our files from [`docker/glimmer_tree`](docker/glimmer_tree). The overlay replaces vLLM files of exactly this image, so the digest is not a build argument. Nothing is compiled.
- Weights are Meta's official INT4 and INT4-assistant checkpoints at pinned revisions. `docker/download.sh` converts them once with the overlay's `convert.py` (checked by SHA-256): the language-model shards are hard links, only the vision tower is dequantized into a bf16 shard.
- Tree verification (`VLLM_TREE=on`, K=15): the drafter proposes 16 nodes, the target scores them in one pass with a tree attention mask and samples a token at every visited node, so the output distribution is the target's at any temperature. Requests with structured output, penalties or logprobs use the plain chain. The vision tower stays in host RAM unless `VISION_ON_GPU=on`.
- The KV cache is always BF16 (`KV_TYPE` is ignored) and the attention backend is `FLASH_ATTN`; the tree kernel was built and tested for that.
- `--structured-outputs-config '{"enable_in_reasoning":true}'` is always on. Without it the Muse reasoning parser never reports the end of reasoning for normal answers, and `json_schema` requests are silently not enforced.
- `REASONING_EFFORT` maps to `--default-chat-template-kwargs`; `TEMPERATURE`/`TOP_P`/`TOP_K` map to `--override-generation-config`.

Notes on the Strata setup:

- Weights are Meta's official `meta-models/Muse-Glimmer-1.5-30B-INT4` and `-INT4-assistant` safetensors, byte-identical to the SHA-256 pins in Strata. The "uncensored" vector offered in the Strata Hugging Face pack is not used.
- Strata is built from source at pinned commit `bf17265` ([alesha-pro/Strata](https://github.com/alesha-pro/Strata), branch `muse-glimmer15-sm86`) with [`docker/strata_sampling.patch`](docker/strata_sampling.patch) applied; the build stops if the patch does not apply. The image is smaller without vision (`STRATA_VISION=off` leaves torch out, ~5 GB).
- The patch keeps DFlash-2 on at temperature > 0. Upstream decodes serially then, at about half the speed. The target's logits for the 16 verified rows are sampled on the GPU (top_k, min_p, top_p, temperature), and a drafted token is accepted when it equals the sample, so the output distribution is the target's. For the same seed the speculative output was identical to the serial one in 6 of 6 tests of 300 tokens. It applies with one GPU, a drafter and `1 <= top_k <= 256` (the server-side `TOP_K` counts, a request's own `top_k` wins); anything else decodes serially. `STRATA_SAMPLE_SPEC=off` forces the serial path for A/B tests.
- A small aiohttp proxy ([`docker/strata_proxy.py`](docker/strata_proxy.py)) sits in front of Strata's server and adds the API key, the model alias and the server-side sampling defaults.
- Limits: one request at a time (others queue), at most 65,536 tokens of context, no `response_format` / `json_schema` (the request fails with 400), no `/metrics`. `max_tokens` defaults to `STRATA_MAX_TOKENS`.
- The drafter always reads Meta's original INT4 assistant checkpoint, so Unsloth's GGUF drafter (a llama.cpp option) does not apply.

Notes on the tqLLM setup:

- tqLLM 3.5.0 ([turbo-tan/tqllm](https://github.com/turbo-tan/tqllm), Apache-2.0) is a C++/CUDA server (`tqserve`). The image `ytan2000/tqllm:3.5.0` is used as is, nothing is compiled; [`docker/Dockerfile.tqllm`](docker/Dockerfile.tqllm) only stamps a build label, and `TQLLM_IMAGE` selects the tag. The upstream compose.yaml still defaults to an old 1.9.0 image, so this repo pins 3.5.0.
- Weights are the maintainer's TurboQuant GGUFs from [YTan2000/Muse-Glimmer-1.5-30B-TQ](https://huggingface.co/YTan2000/Muse-Glimmer-1.5-30B-TQ): TQ_L (15.1 GB, default), TQ_M (12.5), TQ_S (12.0), TQ_XS (11.8); DFlash2 drafter Q8_0 (2.9 GB, default) or Q4_0 (1.6 GB); vision projector BF16 (3.8 GB). They live under `MODELS_DIR/tqllm`; llama.cpp cannot read them and tqLLM does not use the other engines' files.
- Published numbers (the maintainer's, single RTX 3090, greedy, 1 stream, TQ_L + DFlash2 Q8_0, 32K BF16 KV, 19,865 MiB peak VRAM): 273.9 tok/s on short C++ code, 202.9 tok/s on reasoning. They did not reproduce here, see [tqLLM 3.5.0](#tqllm-350-2026-12-21).
- tqLLM 3.5.0 serves Muse with one slot ("Muse runs one slot (--np 1)"), so `PARALLEL` is ignored and other requests queue. `KV_TYPE` `q8_0`/`q4_0` map to `-ctk`/`-ctv`, `f16` to bf16. `VISION` maps to `--mmproj` with `IMAGE_MAX_TOKENS`. `DRAFT` / `DRAFT_N_MAX` map to `-md` / `--draft-max` (engine default 7).
- Reasoning is switched on (`--reasoning on`; tqserve's own default is off). `REASONING_EFFORT` `low`, `medium` and `xhigh` use `--reasoning-effort`; `high` goes through `--chat-template-kwargs`.
- With `CTX_PER_SLOT=auto` the context is `TQLLM_AUTO_CTX` (65536), with the KV cache kept on the GPU (`--kv-host 0`). Output is capped at `TQLLM_MAX_TOKENS` (32768, reasoning included).
- `/health` needs the API key (401 without it); the compose healthcheck and `bench/compare_engines.sh` send it.
- `VISION_ON_GPU` and `KV_UNIFIED` are ignored (the startup log says so).

## Troubleshooting

**The GPU is reset, or Windows crashes, with this engine loaded (WSL2).** On 2026-12-22 and 23 the WSL2 test machine failed six times with the vLLM engine (four times on driver 621.47, twice on 610.88); the same build also completed many runs that day. Twice the server died under load and Windows had recorded a GPU reset (LiveKernelEvent 117, and nvlddmkm event 153 "UCodeReset TDR occurred"). Once Windows itself stopped with bug check 0x20001 (HYPERVISOR_ERROR) while the server was starting, before any request. In two later starts, one on each driver, the power and temperature in `nvidia-smi` froze right after the drafter's weights were loaded, and stayed frozen after the server was stopped. Going back to an older driver did not fix it. The cause is not known; that machine also had blue screens before this engine was used.

- `ENGINE=vllm` with `VISION=on` is blocked in `docker/entrypoint.sh`. After a full power-off, on driver 610.88, the engine started 2 of 2 times without vision (peak 22.0 GB VRAM) and hung with it, with 24,262 of 24,576 MiB in use. A nearly full card is the likely trigger, not a proven one. The first two resets, under load, are not explained by this: one of them happened without vision.
- Frozen readings are the warning sign: if `nvidia-smi` repeats exactly the same power and temperature for 15 seconds under load, stop the server and restart Windows before using the GPU again. With Fast Startup on, "Shut down" is not a full restart; use Restart or `shutdown /s /t 0`. Discard benchmark results from that period, because the card can run above its power limit.
- After a GPU reset every CUDA program dies (vLLM shows "CUDA error: unknown error" or "illegal memory access"), the container restarts through `restart: unless-stopped` in `compose.yaml`, and the power limit goes back to the card's default, so set it again.
- To check: Event Viewer > System, source `nvlddmkm` (GPU reset) and event 1001 (bug check), and `nvidia-smi --query-gpu=power.limit,power.draw,temperature.gpu --format=csv -l 1`.

## Benchmark report

### Measurements with everyday settings (2026-12-22)

One RTX 3090 at a 262.5 W power limit, WSL2, 64K context, temperature 1, `reasoning_effort: xhigh`, top_p 0.95, top_k 64. Script: `bench/bench.py --suite real` (see [Reproduce](#reproduce)). Code = write a module / fix a bug; prose = essay / explanation in Portuguese; 6 answers of up to 2048 tokens per kind. Pooled decode tok/s (tokens ÷ decode time); for 3 streams, aggregate tok/s with 3 concurrent requests. Files: `results/t1x-*.json`.

These runs come first because short code prompts at temperature 0 accept far more drafted tokens than real use does, so those tests do not decide anything here (the short-suite figures further down are for comparison with published numbers only).

| Engine | code, 1 stream | prose, 1 stream | code, 3 streams | prose, 3 streams |
|---|---|---|---|---|
| **vLLM + tree** (`ENGINE=vllm`; 3 runs, 5 runs at 3 streams) | 98.8-104.5 | 97.6-112.4 | 152-159 | 170-196 |
| same build without tree (1 run) | 77.1 | 84.5 | - | - |
| Strata + sampling patch (2 runs) | 79.6-82.5 | 85.1-88.5 | one request at a time | one request at a time |
| Strata upstream (serial) | about 39.6 on short parity prompts | - | - | - |
| ExLlamaV3 1.7 with a tree-16 patch, 4.0 bpw (1 run, not shipped) | 82.2 | 88.2 | - | - |
| previous vLLM engine of this repo (2 runs; 1 run at 3 streams) | 78.7-81.5 | 77.0-85.4 | 143.6 | 160.7 |
| **llama.cpp of this repo, draft 4** (default; 1 run) | 76.6 | 80.0 | 140.7 | 149.6 |
| llama.cpp b13604, K=15 full-block drafts (1 run, not shipped) | 70.5 | 79.2 | 99.5 | 135.2 |
| cobra91/Strata-DualGPU 733839e, Q4_K GGUF: default / ze / ze+tree (1 run each, not shipped) | 54.4 / 54.3 / 54.1 | 59.4 / 62.8 / 59.9 | - | - |
| llama.cpp with GSQ-RCO IQ3_XXS (1 run, not shipped) | 52.8 | 57.7 | 84.9 | 110.8 |

The run-to-run spread between seeds is about 10%, so differences below that are not conclusive. Time per speculative round: Strata 32 ms (chain), vLLM + tree 36-37 ms, cobra91 about 54 ms.

60K-token needle, vLLM + tree, 3 slots (2 runs): prefill 1,622-1,635 tok/s, decode at that depth 125-128 tok/s, needle found.

Short suite, vLLM + tree (`--suite short`: short "code only" prompts, effort low, the kind of test the published figures use): median 327, pooled 304 tok/s at 262.5 W. Published figures that did not reproduce as everyday speed: ~395 tok/s (Cesar7220, at 300 W, short suite), 317-324 (Strata, greedy) and 254 (cobra91, synthetic greedy on an RTX 5080). The prompts, temperature and power differ, so these are not like for like.

Not measured yet:

- Quality of the new vLLM engine (llm-quickbench `quick` profile).
- vLLM with vision on: blocked, see [Troubleshooting](#troubleshooting). The vLLM + tree numbers above come from the engine started without the vision tower.
- Long-term stability: see [Troubleshooting](#troubleshooting).

### Earlier rounds

The sections below are older measurements, each with its date and settings. The vLLM engine of those days is the previous one (a community re-layout of Meta's INT4 weights), not the current build.

### Setup (first round, 2026-12-19)

| | |
|---|---|
| GPU | RTX 3090 24 GB, PCIe 4.0 x16, **power-limited to 262.5 W** (default 390 W), driver 610.88 |
| Host | Intel Core Ultra 7 270K Plus, WSL2 Debian 13 (16 GB RAM visible to WSL) |
| Model | `meta-models/Muse-Glimmer-1.5-30B-GGUF`: INT4 QAT Q4_K (15.7 GB) + DFlash-2 drafter (1.9 GB) + INT4 vision projector (1.7 GB) |
| Engines | llama.cpp `055a5ff6d` (CUDA 13.0, sm_86); Magnitude 0.3.41 (official Docker image) |
| Requests | temperature 1.0, top_p 0.95, top_k 64, `reasoning_effort: low`, 1,024 output tokens, streamed |
| Date | 2026-12-19 |

Tests (identical for every engine, script in [`bench/`](bench/)):

1. **Vision**: a generated image with the number 742, a red square and a blue circle; pass = all three named correctly (temperature 0).
2. **Tool calling**: two tools, one prompt that needs both; pass = both called with correct arguments, then a correct final answer after the tool results are sent back.
3. **Structured output**: strict `json_schema` (`additionalProperties: false`, fixed array length), 3 runs at temperature 1.0, each validated with `jsonschema`.
4. **Speed**: 1, 2 and 3 simultaneous streams, a coding prompt and a prose prompt. Per-stream tok/s = output tokens ÷ time after the first token; aggregate = all output tokens ÷ wall time.
5. **Long context**: a 237,192-token prompt with a fact buried at 37% depth; pass = the fact is returned.

### Features

| Config | Vision | Tools | JSON schema | 237K needle | Peak VRAM |
|---|---|---|---|---|---|
| **llama.cpp · Q4_K · 3 × 256K · q8_0 KV** ✅ | ✅ | ✅ | ✅ 3/3 | ✅ | 24.2 GB |
| llama.cpp · Q4_K · 2 × 256K · q8_0 KV | ✅ | ✅ | ✅ 3/3 | ✅ | 22.3 GB |
| llama.cpp · Magnitude IQ3_XXS · 3 × 256K | ✅ | ✅ | ✅ 3/3 | ✅ | 20.7 GB |
| Magnitude 0.3.41 · Q4_K · 512K | ❌ 0/4 (read 742 as 247, 2474…) | ✅ | ✅ 3/3 | ✅ | 23.0 GB |

### Decode speed (tok/s, aggregate across streams)

Engine comparison, with llama.cpp at Meta's suggested `--spec-draft-n-max 15` and Magnitude at its own defaults (see the tuning section for the final, faster setting):

| Config | Code ×1 | Code ×2 | Code ×3 | Prose ×1 | Prose ×2 | Prose ×3 |
|---|---|---|---|---|---|---|
| **llama.cpp · Q4_K · 3 × 256K** | 106.9 | 122.2 | **136.4** | 51.9 | 65.2 | **74.6** |
| llama.cpp · Q4_K · 2 × 256K | 88.2 | 135.2 | 118.2¹ | 51.1 | 65.8 | 59.0¹ |
| llama.cpp · IQ3_XXS · 3 × 256K | 76.2 | 111.1 | 135.8 | 39.2 | 58.1 | 69.9 |
| Magnitude · Q4_K | 97.4 | 100.6 | 95.6 | 49.0 | 63.0 | 60.1 |

¹ Only 2 slots: the third request waits in the queue (TTFT 17–31 s).

Per-stream speed at 3 streams: llama.cpp Q4_K 46–54 (code) / 25 (prose); Magnitude 32–35 / 20.

Single-stream numbers vary about ±10% between runs with sampling at temperature 1.0 (the two identical Q4_K single-stream runs gave 88.2 and 106.9 tok/s), so treat differences under ~15% in the ×1 columns as noise.

### Long context (237,192-token prompt, single stream)

| Config | Prefill | Time to first token | Decode at that depth | Needle |
|---|---|---|---|---|
| llama.cpp · Q4_K · 3 × 256K | 763 tok/s | 311 s | 65.7 tok/s | ✅ |
| llama.cpp · Q4_K · 2 × 256K | 765 tok/s | 310 s | 65.3 tok/s | ✅ |
| llama.cpp · IQ3_XXS | 770 tok/s | 308 s | 57.4 tok/s | ✅ |
| Magnitude · Q4_K | 572 tok/s | 415 s | 54.1 tok/s | ✅ |

Prefill starts at ~1,100 tok/s and falls to ~780 tok/s by 230K tokens (llama.cpp).

### Tuning the drafter on llama.cpp: `DRAFT_N_MAX`

With sampling at temperature 1.0, long drafts are mostly rejected, so a shorter draft wins. Final repo build, 3 × 256K, q8_0 KV; mean of 2 runs (range in brackets), aggregate tok/s:

| `DRAFT_N_MAX` | Code ×1 | Code ×2 | Code ×3 | Prose ×1 | Prose ×2 | Prose ×3 | Draft acceptance (code / prose) |
|---|---|---|---|---|---|---|---|
| 15 (Meta's suggestion) | 93 (90–97) | 108 (93–123) | 131 (130–132) | 50 | 65 | 75 | 19% / 7% |
| 6 (previous default) | **113** (112–113) | **160** (158–164) | **176** (175–177) | 61 | 89 | 102 | 47% / 18% |
| **4 (llama.cpp default)** | 96 (95–98) | 113 (90–136) | 170 (166–174) | 63 | 89 | 113 | 55% / 27% |
| 3 (1 run) | 90 | 139 | 161 | 64 | 94 | 115 | 62% / 36% |

`6` is the best setting for code (+21% single stream, +34% with 3 streams over `15`) and close to the best for prose; `4` is slightly better if you mostly generate prose. All features passed in every tuning run.

Re-tuned on 2026-12-21 with Unsloth's drafter in a production-like setup: temperature 0, `reasoning_effort: xhigh` (most output is reasoning text), 3 × 262,144 context, q8_0 KV, 512 output tokens, one run per value (temperature 0 is deterministic). Script [`bench/tune_draft.sh`](bench/tune_draft.sh), results `results/tune0-d<N>.json`. Aggregate tok/s:

| `DRAFT_N_MAX` | Code ×1 | Code ×3 | Prose ×1 | Prose ×3 | Draft acceptance (code / prose) |
|---|---|---|---|---|---|
| 2 | 47 | 121 | 42 | 112 | 67% / 58% |
| 3 | 82 | 155 | 77 | 156 | 56% / 55% |
| **4 (llama.cpp default)** | **89** | **158** | **80** | **169** | 46% / 47% |
| 5 | 89 | 135 | 77 | 123 | 37% / 35% |
| 6 | 92 | 140 | 78 | 121 | 33% / 30% |
| 8 | 68 | 131 | 68 | 124 | 26% / 25% |
| 10 | 67 | 127 | 66 | 107 | 22% / 18% |
| 12 | 67 | 115 | 65 | 110 | 17% / 17% |
| 16 | 66 | 113 | 66 | 105 | 14% / 13% |

Even with greedy decoding a longer draft does not pay off when the model reasons: `4` is 13% (code) and 40% (prose) faster than `6` with 3 streams and within 4% with one stream, so it is the default. With mostly short code answers at temperature 1.0 and one user, `DRAFT_N_MAX=6` is still ~15% faster (table above).

### Findings (first round)

- **llama.cpp + Meta's Q4_K won that round.** With the drafter tuned in that round (`DRAFT_N_MAX=6`): 113 tok/s single stream and 176 tok/s aggregate on code with 3 streams (the default is now 4, see the re-tune above). It is the only engine that passed every check, it scales with concurrency (136 tok/s aggregate on code with 3 streams vs 96 for Magnitude), and it prefills long prompts 33% faster.
- **Magnitude** reached a similar single-stream speed (97 tok/s code) but its aggregate throughput stays flat at 96–101 tok/s as streams are added (no gain from batching), and its vision path misread the test image in all 4 runs with the same projector file that llama.cpp read correctly every time. Its published 159 tok/s on an RTX 3090 was a single stream on a 4K coding prompt on their machine; this card is power-limited to 262.5 W.
- **Magnitude's IQ3_XXS quant** (11.3 GB) frees ~3.5 GB of VRAM but decodes roughly 15–30% slower than Q4_K on Ampere (IQ-quant dequantization costs more compute), so the extra memory isn't worth it here.
- **Speculative decoding**: with Meta's suggested 15 draft tokens, only 19% (code) and 7% (prose) of drafted tokens were accepted at temperature 1.0. Cutting it to 6 raised acceptance to 47% / 18% and throughput by 21–37%. Code is still ~1.8× faster than prose because it is more predictable.
- **Power limit**: this RTX 3090 is capped at 262.5 W. At the default 350–390 W expect noticeably higher numbers.
- vLLM was not part of this first round (the official recipe has no Ampere path). Strata and tqLLM were tested later (below), and the current vLLM build is in [Measurements](#measurements-with-everyday-settings-2026-12-22).

Raw results (one JSON per run, including server timings and draft statistics) are in [`results/`](results/); `tune-d<N>-r<run>.json` are the tuning runs.

### Engine comparison 2026-12-21: llama.cpp vs Strata (and Meta vs Unsloth drafter)

Same RTX 3090 (262.5 W), `reasoning_effort: low`, 512 output tokens, 1 and 3 simultaneous streams, script [`bench/compare_engines.sh`](bench/compare_engines.sh) (results in `results/cmp-*.json`). llama.cpp: 3 slots, `CTX_PER_SLOT=auto`, `DRAFT_N_MAX` 6. Strata: 64K context, built without vision. Temperature 0 is deterministic, so it ran once; temperature 1.0 also ran once (±10% noise, see above). vLLM was not part of this run. The Strata column is upstream Strata, before our sampling patch. Aggregate tok/s, per-stream in brackets for ×3:

| | Strata | llama.cpp + Meta drafter | llama.cpp + Unsloth drafter |
|---|---|---|---|
| Code ×1, temp 0 | 101 | 110 | 108 |
| Code ×3, temp 0 | 100 (queued, 101 each) | 173 (61 each) | 173 (61 each) |
| Prose ×1, temp 0 | 74 | 70 | 71 |
| Prose ×3, temp 0 | 73 (queued) | 108 (37–38 each) | 110 |
| Code ×1, temp 1.0 | 40 (no speculation) | 78 | 92 |
| Code ×3, temp 1.0 | 39 (queued) | 140 | 153 |
| Draft acceptance, code / prose (temp 0) | 3.0 / 2.2 tokens per round (Strata reports tau) | 42% / 21% | 42% / 21% |
| 60K needle: prefill, TTFT, decode at depth | 988 tok/s, 60 s, 95 tok/s ✅ | 1,068 tok/s, 56 s, 91 tok/s ✅ | not run |
| Features | tools ✅, vision ❌ (not built), json_schema ❌ (400) | ✅ ✅ ✅ (earlier runs) | same |

Findings:

- Strata's ~285–317 tok/s claim is real but depends on the prompt. A speculative round takes ~30 ms with a 16-token draft block, so tok/s scales with how many drafted tokens are accepted. On a trivial greedy prompt (37×19) it reached 281 tok/s with 7.7 tokens per round; on this repo's coding prompt only 3.0 tokens per round were accepted, giving 101 tok/s, the same as llama.cpp (110).
- With 3 streams llama.cpp gives 1.7× Strata's throughput (batching). Strata queues requests: the 3rd stream waited ~10–14 s for its first token.
- At temperature 1.0 upstream Strata turns speculation off: 40 tok/s, about half of llama.cpp. Our sampling patch removes this, see [Measurements](#measurements-with-everyday-settings-2026-12-22).
- Long context is similar: Strata's prefill is 7% slower, its decode at 59K depth 4% faster.
- Unsloth's drafter GGUF (99.92% of weights identical to Meta's checkpoint, against 77.57% for Meta's own GGUF) gave the same acceptance and speed at temperature 0 (within 1%). The 18% / 9% gap at temperature 1.0 is a single sampled run, within the known noise. It is the default anyway: same speed, more exact weights. With llama-benchy and the issue #35260 reproduction both drafters show the same acceptance cliff past 2,048 tokens (e.g. 218/222 accepted at 1.7K, 162/552 at 3.7K, identical counts), because both have the same 2048-token sliding window.
- Echo probe (llama.cpp issue #35260): with `reasoning_effort: low` and the chat template, the model answered instead of echoing the book text, so acceptance stayed flat (~22% on llama.cpp, 2.2–2.6 tokens per round on Strata) from 1.7K to 7.6K tokens. The acceptance cliff did not reproduce in this setup. It should only appear when the model copies text from more than 2048 tokens back (the drafter's sliding window), and Strata's drafter has the same window (W=2048).
- Recommendation at the time: keep llama.cpp as the default, Strata only for greedy decoding. Superseded by the sampling patch and the measurements at temperature 1, see [Choosing the engine](#choosing-the-engine-vllm-llamacpp-strata-or-tqllm).

### tqLLM 3.5.0 (2026-12-21)

Same RTX 3090 (262.5 W) and the same [`bench/compare_engines.sh`](bench/compare_engines.sh) run as above (`reasoning_effort: low`, 512 output tokens), with `ENGINE=tqllm`: TQ_L + DFlash2 Q8_0 drafter + vision projector, 64K context, q8_0 KV, 19.8 GB VRAM. Results in `results/cmp-tqllm-*.json`. Aggregate tok/s:

| | tqLLM 3.5.0 | llama.cpp + Unsloth drafter |
|---|---|---|
| Code ×1, temp 0 | 53 | 108 |
| Code ×3, temp 0 | 54 (queued: first token after 0.4 / 9.6 / 19 s) | 173 |
| Prose ×1 / ×3, temp 0 | 36 / 36 (queued) | 71 / 110 |
| Code ×1 / ×3, temp 1.0 | 28 / 28 (no speculation: `draft_n` 0) | 92 / 153 |
| Draft acceptance, code / prose (temp 0) | 15% / 9% | 42% / 21% |
| 60K needle: prefill, TTFT, decode at depth | 1,330 tok/s, 45 s, 19 tok/s ✅ | 1,068 tok/s, 56 s, 91 tok/s ✅ (Meta drafter) |
| Vision | ✅ | ✅ |
| Tool calls (plain, and 3 streamed at once) | ❌ | ✅ |
| JSON schema | ❌ (ignored, plain text returned) | ✅ |

Findings:

- **The 273.9 tok/s claim did not reproduce.** With the maintainer's own setup (32K BF16 KV, no vision, greedy, default reasoning) a short C++ prompt decoded at 67 tok/s, because the template's default effort (xhigh) makes the model reason first and the drafter predicts reasoning text poorly. With `reasoning_effort: low` the same prompt reached 126–132 tok/s, and this repo's longer Python prompt 54 tok/s over 512 tokens and 84–90 tok/s over 2,048. The production setup here (64K q8_0 KV, vision loaded) was within 5–7% of the maintainer's setup, so the settings are not the cause. Part of the gap may be this card's 262.5 W power limit, but not a factor of two.
- **One request at a time.** tqLLM 3.5.0 serves Muse with one slot regardless of `--np`, so 3 streams queue like Strata's.
- **No speculation when sampling.** At temperature 1.0 the drafter is not used (28 tok/s, the plain decode speed). Use temperature 0 to get any benefit from DFlash2.
- **Decode at depth is slow:** 19 tok/s after a 59K-token prompt (llama.cpp: 91), although prefill is 25% faster.
- **Tool calls:** the model emits correct calls (`<atem:function_calls>…`), but tqserve 3.5.0 returns them as plain text with `finish_reason: stop`. Muse ("ATEM") tool-call parsing landed upstream in commit `b6db501` on 2026-12-20, one day after the 3.5.0 release, so it needs a newer release (or a source build of `main`). `response_format` / `json_schema` is not supported.
- Recommendation: do not use it yet; re-test tqLLM when a release with ATEM tool calls is out.

### Prebuilt image vs. local build

This section is about llama.cpp. The benchmarks above were run on a locally compiled llama.cpp (`055a5ff6d`, CUDA 13, sm_86 only). The repo now uses the official prebuilt image (`server-cuda-b13499`, CUDA 12). Re-checked with the same settings using [llm-quickbench](https://github.com/bgeneto/llm-quickbench) (`quick` profile, 67 items, temperature 0):

| | Local build | Prebuilt image |
|---|---|---|
| Quality score | 95.9 | 96.6 |
| Wall time | 661 s | 643 s |
| Decode tok/s (median / token-weighted) | 159 / 145 | 150 / 139 |
| Prefill tok/s, 32K prompt | 1,118 | 1,114 |

Same quality and prefill; decode measured 4–6% lower but total time was 3% shorter (the two runs produced different amounts of text). Startup goes from a long compile to a ~4 GB image pull.

## Building llama.cpp yourself (optional)

`ENGINE=llamacpp` only. Not needed and not faster: the prebuilt image already contains kernels for the RTX 3090 (sm_86), and every gain measured here comes from runtime settings (drafter length, KV type, slots, vision on CPU). Build only if you want to pin an arbitrary commit or apply patches:

```bash
docker compose -f compose.yaml -f compose.build.yaml up -d --build
```

## Reproduce

```bash
bench/run_bench.sh my-run     # against the running server; writes results/my-run.json
```

Set `LONG_TOKENS=0` to skip the 5-minute long-context test.

The everyday-settings measurements (needs `httpx`, `jsonschema` and `pillow`):

```bash
python3 bench/bench.py --suite real --effort xhigh --temperature 1 --max-tokens 2048 \
  --key "$API_KEY" --name my-real --out results/my-real.json
python3 bench/bench.py --suite short --key "$API_KEY" --name my-short --out results/my-short.json   # short code prompts, effort low
```

### Running the comparison

```bash
bench/compare_engines.sh strata llama-meta llama-unsloth   # ~8 min per config; vllm and tqllm are also accepted
```

It starts each config with `docker compose` (your `.env` is not modified) and writes `results/cmp-<config>-{t0,t1,echo,long}.json`. New `bench/bench.py` flags used by it:

- `--temperature T`: sampling temperature for the speed tests (default: the server's)
- `--echo-probe`: run only the echo-cliff probe (acceptance vs. prompt length when the model repeats book text)
- `--no-features`: skip the vision / tools / json_schema checks
- `--kinds code,prose`: which speed prompts to run (`code`, `prose` or both)

## License

Model weights: Apache 2.0 (Meta). llama.cpp: MIT. vLLM: Apache 2.0. The `glimmer_q4` overlay downloaded at build time is [Cesar7220/Muse-Glimmer-1.5-30B-RTX3090](https://github.com/Cesar7220/Muse-Glimmer-1.5-30B-RTX3090) (Apache-2.0, an adaptation of tonyd2wild/Muse-Glimmer-1.5-30B-vLLM-2x-RTX3090, also Apache-2.0; neither is affiliated with this repository); its LICENSE and NOTICE are installed in the image under `/usr/share/doc/glimmer_q4/`. Our tree-verification and vision-offload code in [`docker/glimmer_tree`](docker/glimmer_tree) is Apache-2.0, see its [NOTICE](docker/glimmer_tree/NOTICE). Strata: MIT (Copyright (c) 2026 Niko1221 and the Strata contributors); [`docker/strata_sampling.patch`](docker/strata_sampling.patch) is offered under the same MIT licence. tqLLM: Apache 2.0 (its TurboQuant GGUFs: see the model card).
