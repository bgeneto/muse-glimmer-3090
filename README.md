# Muse Glimmer 1.5 30B on a single RTX 3090

A self-contained Docker setup that serves Meta's **Muse Glimmer 1.5 30B** on one 24 GB RTX 3090 with:

- **3 concurrent streams**, context sized automatically to the free VRAM by default (benchmarked at a fixed **3 × 256K**, 786,432-token q8_0 KV pool)
- **Vision** (image input; encoder on CPU so it costs 0 VRAM)
- **Tool calling** (parallel calls + tool-result round trip)
- **Structured output** (strict `json_schema`, grammar-enforced)
- **DFlash-2 speculative decoding** with Meta's drafter in [Unsloth's more exact GGUF conversion](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF), tuned for this card
- **~89 tok/s single stream and ~158–169 tok/s aggregate with 3 streams** with reasoning at `xhigh` and temperature 0 (~96 / ~170 tok/s on code at temperature 1.0), on a power-limited 262.5 W card
- OpenAI-compatible API with an API key

It is the winner of a head-to-head benchmark on the same machine (full report below): **llama.cpp** with **Meta's official INT4 (QAT) Q4_K GGUF**, beating Magnitude 0.3.41 and a 3-bit IQ3_XXS quant.

**vLLM and Strata are also available as engines.** One variable in `.env` picks the engine: `ENGINE=llamacpp` (default), `ENGINE=vllm` or `ENGINE=strata`. The rest of `.env` stays the same and is translated for each engine. vLLM decodes ~20–30% faster but holds a smaller KV pool. Strata is a hand-written sm_86 CUDA engine that serves one request at a time with up to 64K context; it is fast only on predictable output with greedy decoding (see [Choosing the engine](#choosing-the-engine-llamacpp-vllm-or-strata)).

## Quick start

```bash
git clone https://github.com/bgeneto/muse-glimmer-3090.git
cd muse-glimmer-3090
cp .env.example .env        # set API_KEY, and anything else you want to change
docker compose up -d        # downloads the models and the engine image on first run
docker compose logs -f server  # llama.cpp: "server is listening"; vLLM: "Application startup complete"
```

To switch engines, change `ENGINE` in `.env` and run `docker compose up -d` again. Each engine gets its own image tag (`muse-glimmer:llamacpp`, `muse-glimmer:vllm`, `muse-glimmer:strata`) and its own model files, so switching back and forth downloads and builds nothing new after the first time. The image "build" only wraps the prebuilt engine image (for vLLM it also applies a one-file Python patch), so it takes seconds; Strata is the exception and is compiled from source (~85 s).

Requirements: Linux or WSL2, a recent NVIDIA driver (CUDA 12.8+), Docker with the NVIDIA Container Toolkit, ~25 GB of disk. Nothing is compiled (except with `ENGINE=strata`, built from source in ~85 s): llama.cpp is the official prebuilt `ghcr.io/ggml-org/llama.cpp:server-cuda` image, pinned to the benchmarked build (b13499); vLLM is the day-0 `vllm/vllm-openai:muse-glimmer-15` image (CUDA 13, so it needs a driver that supports CUDA 13).

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer $API_KEY" -H "Content-Type: application/json" \
  -d '{"model":"muse-glimmer-1.5","reasoning_effort":"high",
       "messages":[{"role":"user","content":"Write a binary search in Rust."}]}'
```

- Base URL: `http://HOST:8080/v1` · model name: `muse-glimmer-1.5` (`MODEL_ALIAS`)
- Reasoning: `reasoning_effort` = `low` | `medium` | `high` | `xhigh` (model default `xhigh`). Use `high`/`xhigh` for coding and agents, `low` for snappy replies.
- Images: standard OpenAI `image_url` content parts (data URIs work).
- Metrics: `http://HOST:8080/metrics` (Prometheus, both engines); llama.cpp also has `/slots`.

## Configuration (`.env`)

All engines read the same variables. Where an engine has no equivalent, the variable is ignored and the startup log says so.

| Variable | Default | What it does |
|---|---|---|
| `ENGINE` | `llamacpp` | Inference engine: `llamacpp`, `vllm` or `strata`. The only setting needed to switch |
| `API_KEY` | `change-me` | Bearer key; empty disables auth |
| `PORT` / `BIND_ADDR` | `8080` / `0.0.0.0` | Published port / interface (`127.0.0.1` = local only) |
| `PARALLEL` | `3` | Concurrent streams (llama.cpp slots; vLLM `--max-num-seqs`). Strata ignores it: one request at a time, the others queue |
| `CTX_PER_SLOT` | `auto` | Max context per stream. `auto` = the largest that fits in VRAM (llama.cpp: `--fit on` without `--ctx-size`, total split across slots, 3 × 279K on the test card; vLLM: `--max-model-len auto` over its KV pool, 330K on the test card). A number fixes it: llama.cpp then reserves `PARALLEL × CTX_PER_SLOT`, vLLM uses it as `--max-model-len` with one shared pool. The benchmarks used `262144`. Strata: `auto` = 65536, any number is clamped to 65536 |
| `FIT_MARGIN_MIB` | `2048` | llama.cpp with `CTX_PER_SLOT=auto`: VRAM left free (`--fit-target`). With llama.cpp's 1 GB default the card ended up ~0.3 GB from full (the fit can't measure the drafter) and decoded 6–12% slower; 2 GB gave 3 × 279K tokens at full speed |
| `KV_TYPE` | `q8_0` | KV cache type: `q8_0` (vLLM: fp8), `f16` (vLLM: bf16), `q4_0` (llama.cpp only; vLLM falls back to fp8). Strata ignores it (own KV cache) |
| `KV_UNIFIED` | `off` | llama.cpp: `on` = one shared KV pool and prompt sharing between slots (vLLM always works this way). Ignored by Strata |
| `VISION` | `on` | Load the vision encoder (`off` saves memory and startup time) |
| `VISION_ON_GPU` | `off` | llama.cpp: `on` = faster image encoding but ~1.7 GB VRAM; won't fit with 3 × 256K. vLLM always encodes on the GPU |
| `IMAGE_MAX_TOKENS` | `4096` | llama.cpp: max tokens per image (ignored by vLLM and Strata) |
| `VLLM_MAX_IMAGES` | `2` | vLLM: max images per request |
| `REASONING_EFFORT` | empty | Default effort for requests that don't send one (`low`…`xhigh`); empty = model default, `xhigh` for Glimmer 1.5. A request's own `reasoning_effort` wins. Strata's own default is `low`, so with an empty value the server passes `xhigh` explicitly |
| `DRAFT` / `DRAFT_N_MAX` | `on` / engine default | DFlash-2 drafter and max drafted tokens per step; empty = 4 on llama.cpp, 7 on vLLM (the tested values). Strata always runs DFlash-2 (`DRAFT=off` cannot be honored) and ignores `DRAFT_N_MAX`. llama.cpp drafter file: `DRAFT_REPO` / `DRAFT_FILE`, default Unsloth's `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`; Meta's is `meta-models/Muse-Glimmer-1.5-30B-GGUF` / `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` |
| `TEMPERATURE` / `TOP_P` / `TOP_K` | `1.0` / `0.95` / `64` | Server-side default sampling (Meta's recommendation); requests can override |
| `GPU_ID` | `0` | GPU to use |
| `MODELS_DIR` | `./models` | Where the model files live (each engine downloads its own) |
| `CACHE_DIR` | `./cache` | vLLM compile cache; makes restarts faster |
| `LLAMA_IMAGE` | `ghcr.io/ggml-org/llama.cpp:server-cuda-b13499` | Prebuilt llama.cpp image; use `…:server-cuda` for the latest build (then `docker compose up -d --build`) |
| `STRATA_MODEL_DIR` | `strata` | Strata: model subdirectory under `MODELS_DIR` (Meta's INT4 and INT4-assistant safetensors) |
| `STRATA_MAX_TOKENS` | `16384` | Strata: max output tokens per request, reasoning included (Strata's cap). Its own default of 2048 would truncate clients that send no `max_tokens`; prompt + `max_tokens` + 16 must fit in the 64K context |
| `STRATA_VISION` | `on` | Strata, build arg: `off` leaves torch out of the image (~5 GB smaller; image requests fail). Applies when the image is built |
| `VLLM_IMAGE` | `vllm/vllm-openai:muse-glimmer-15` | vLLM image (day-0, vLLM 0.36 nightly) |
| `VLLM_GPU_UTIL` | — (0.92) | vLLM: fraction of VRAM it may use; the KV pool gets what is left after weights, activations and CUDA graphs (0.92 → ~330K tokens on the test card) |
| `VLLM_KV_CACHE_MEMORY` | — | vLLM: fixed KV budget in bytes instead (`3200000000` ≈ 359K tokens also worked on the test card) |
| `VLLM_MAX_BATCHED_TOKENS` | `2048` | vLLM prefill chunk; larger needs more activation memory |
| `EXTRA_ARGS` | — | Appended verbatim to `llama-server` / `vllm serve` |

**VRAM budget** with llama.cpp and a fixed context (peak, including ~0.9 GB used by the Windows desktop on this machine): 3 × 256K → **24.2 GB of 24.6 GB**; 2 × 256K → 22.3 GB. With `CTX_PER_SLOT=auto` each engine checks the free VRAM at startup and logs the context it picked (llama.cpp: `n_ctx`/`n_ctx_seq`; vLLM: "GPU KV cache size" and the fitted max model length). If a fixed value gives out-of-memory errors (for example, a monitor on the same card), lower it or go back to `auto`.

## Choosing the engine: llama.cpp, vLLM or Strata

| | `ENGINE=llamacpp` | `ENGINE=vllm` | `ENGINE=strata` |
|---|---|---|---|
| Model files | Meta's INT4 Q4_K GGUF + mmproj + Unsloth's DFlash-2 GGUF (~19 GB) | [GuilhermeCBR/Muse-Glimmer-1.5-30B-INT4-vLLM](https://huggingface.co/GuilhermeCBR/Muse-Glimmer-1.5-30B-INT4-vLLM) + its drafter (~17 GB): Meta's INT4 weights re-laid-out for vLLM's Marlin kernels, codes reused byte for byte | Meta's original packed INT4 safetensors, `meta-models/Muse-Glimmer-1.5-30B-INT4` + `-INT4-assistant` (~17 GB) |
| Context with `CTX_PER_SLOT=auto` (test card) | 3 slots × 279K tokens (837K total) | One shared pool of 330K tokens; one request can use all of it, 3 streams share it | 1 request at a time, up to 65,536 tokens |
| Code, 1 stream (temp 0) | 111 tok/s | 132 tok/s | 101 tok/s ¹ |
| Code, 3 streams, aggregate | 183 tok/s | 239 tok/s | 100 tok/s (requests queue) ¹ |
| Prefill (30K → 62K prompt) | ~1,460 → 1,900 tok/s | ~1,300 → 1,710 tok/s | ~990 tok/s (60K prompt) ¹ |
| Vision · tools · JSON schema | ✅ ✅ ✅ | ✅ ✅ ✅ (JSON-schema requests answer without reasoning) | not tested · ✅ · ❌ (400) ¹ ² |
| Vision encoder | CPU (0 VRAM) | GPU | Loaded on the first image (needs `STRATA_VISION=on`) |
| Maturity | Official release image | Nightly day-0 image + community checkpoint + a one-file patch | Built from source at a pinned commit of a research engine, behind a small proxy |

Same RTX 3090 (262.5 W), measured 2026-12-19 with temperature 0, `reasoning_effort: low`, 768 output tokens. Neither engine slows down sharply with long context when the model writes new text: a coding task after 62K tokens of unrelated text still decoded at 107 (llama.cpp) and 121 (vLLM) tok/s.

¹ Measured later (2026-12-21) with 512 output tokens, see [Engine comparison](#engine-comparison-2026-12-21-llamacpp-vs-strata-and-meta-vs-unsloth-drafter); the llama.cpp numbers from that run (110 and 173 tok/s) are close to the ones above. ² The image was built without vision for that run; vision is untested.

Pick **vLLM** for 2–3 users with short to medium contexts; pick **llama.cpp** if several requests need close to 256K tokens at the same time. Pick **Strata** only for a single user with greedy decoding (temperature 0), contexts up to 64K, highly predictable output and no JSON schema; otherwise it is slower than llama.cpp (see the comparison below).

Notes on the Strata setup:

- Weights are Meta's official `meta-models/Muse-Glimmer-1.5-30B-INT4` and `-INT4-assistant` safetensors, byte-identical to the SHA-256 pins in Strata. The "uncensored" vector offered in the Strata Hugging Face pack is not used.
- Strata is built from source at pinned commit `84fd125` ([alesha-pro/Strata](https://github.com/alesha-pro/Strata), branch `muse-glimmer15-sm86`). The build takes ~85 s; the image is 2.67 GB without vision (`STRATA_VISION=off`, ~5 GB smaller than with torch).
- A small aiohttp proxy ([`docker/strata_proxy.py`](docker/strata_proxy.py)) sits in front of Strata's server and adds the API key, the model alias and the server-side sampling defaults.
- Limits: one request at a time (others queue), at most 65,536 tokens of context, no `response_format` / `json_schema` (the request fails with 400), no `/metrics`. At temperature > 0 Strata decodes serially without speculation. `max_tokens` defaults to `STRATA_MAX_TOKENS`.
- The drafter always reads Meta's original INT4 assistant checkpoint, so Unsloth's GGUF drafter (a llama.cpp option) does not apply.

Notes on the vLLM setup:

- The official vLLM recipe targets Blackwell, Hopper and AMD only. Meta's INT4 package needs a small Python patch (vllm-patch/0001 from [muse-glimmer-1.5-int4-vllm-ampere](https://github.com/guilhermedemelocabral/muse-glimmer-1.5-int4-vllm-ampere), Apache-2.0), which `docker/Dockerfile.vllm` downloads from a pinned commit, checks by SHA-256 and applies at build time. Its patch 0002 is already in vLLM 0.36.
- `--disable-extensible-kv-cache` is on unless `VLLM_KV_CACHE_MEMORY` is set. This build's default "extensible" KV cache keeps ~2.5 GB for transient activations after warmup and left 0.3 GB (about 3K tokens) for the KV cache on a 24 GB card.
- `--structured-outputs-config '{"enable_in_reasoning":true}'` is always on. Without it, the day-0 Muse reasoning parser never reports the end of reasoning for normal answers, and `json_schema` requests are silently not enforced.
- `REASONING_EFFORT` maps to `--default-chat-template-kwargs`; `TEMPERATURE`/`TOP_P`/`TOP_K` map to `--override-generation-config`.

## Benchmark report

### Setup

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

### Tuning the drafter: `DRAFT_N_MAX`

With sampling at temperature 1.0, long drafts are mostly rejected, so a shorter draft wins. Final repo build, 3 × 256K, q8_0 KV; mean of 2 runs (range in brackets), aggregate tok/s:

| `DRAFT_N_MAX` | Code ×1 | Code ×2 | Code ×3 | Prose ×1 | Prose ×2 | Prose ×3 | Draft acceptance (code / prose) |
|---|---|---|---|---|---|---|---|
| 15 (Meta's suggestion) | 93 (90–97) | 108 (93–123) | 131 (130–132) | 50 | 65 | 75 | 19% / 7% |
| 6 (previous default) | **113** (112–113) | **160** (158–164) | **176** (175–177) | 61 | 89 | 102 | 47% / 18% |
| **4 (default here)** | 96 (95–98) | 113 (90–136) | 170 (166–174) | 63 | 89 | 113 | 55% / 27% |
| 3 (1 run) | 90 | 139 | 161 | 64 | 94 | 115 | 62% / 36% |

`6` is the best setting for code (+21% single stream, +34% with 3 streams over `15`) and close to the best for prose; `4` is slightly better if you mostly generate prose. All features passed in every tuning run.

Re-tuned on 2026-12-21 with Unsloth's drafter in a production-like setup: temperature 0, `reasoning_effort: xhigh` (most output is reasoning text), 3 × 262,144 context, q8_0 KV, 512 output tokens, one run per value (temperature 0 is deterministic). Script [`bench/tune_draft.sh`](bench/tune_draft.sh), results `results/tune0-d<N>.json`. Aggregate tok/s:

| `DRAFT_N_MAX` | Code ×1 | Code ×3 | Prose ×1 | Prose ×3 | Draft acceptance (code / prose) |
|---|---|---|---|---|---|
| 2 | 47 | 121 | 42 | 112 | 67% / 58% |
| 3 | 82 | 155 | 77 | 156 | 56% / 55% |
| **4 (default here)** | **89** | **158** | **80** | **169** | 46% / 47% |
| 5 | 89 | 135 | 77 | 123 | 37% / 35% |
| 6 | 92 | 140 | 78 | 121 | 33% / 30% |
| 8 | 68 | 131 | 68 | 124 | 26% / 25% |
| 10 | 67 | 127 | 66 | 107 | 22% / 18% |
| 12 | 67 | 115 | 65 | 110 | 17% / 17% |
| 16 | 66 | 113 | 66 | 105 | 14% / 13% |

Even with greedy decoding a longer draft does not pay off when the model reasons: `4` is 13% (code) and 40% (prose) faster than `6` with 3 streams and within 4% with one stream, so it is the default. With mostly short code answers at temperature 1.0 and one user, `DRAFT_N_MAX=6` is still ~15% faster (table above).

### Findings

- **llama.cpp + Meta's Q4_K wins.** With the drafter tuned in that round (`DRAFT_N_MAX=6`): 113 tok/s single stream and 176 tok/s aggregate on code with 3 streams (the default is now 4, see the re-tune above). It is the only engine that passed every check, it scales with concurrency (136 tok/s aggregate on code with 3 streams vs 96 for Magnitude), and it prefills long prompts 33% faster.
- **Magnitude** reached a similar single-stream speed (97 tok/s code) but its aggregate throughput stays flat at 96–101 tok/s as streams are added (no gain from batching), and its vision path misread the test image in all 4 runs with the same projector file that llama.cpp read correctly every time. Its published 159 tok/s on an RTX 3090 was a single stream on a 4K coding prompt on their machine; this card is power-limited to 262.5 W.
- **Magnitude's IQ3_XXS quant** (11.3 GB) frees ~3.5 GB of VRAM but decodes roughly 15–30% slower than Q4_K on Ampere (IQ-quant dequantization costs more compute), so the extra memory isn't worth it here.
- **Speculative decoding**: with Meta's suggested 15 draft tokens, only 19% (code) and 7% (prose) of drafted tokens were accepted at temperature 1.0. Cutting it to 6 raised acceptance to 47% / 18% and throughput by 21–37%. Code is still ~1.8× faster than prose because it is more predictable.
- **Power limit**: this RTX 3090 is capped at 262.5 W. At the default 350–390 W expect noticeably higher numbers.
- vLLM was not part of this first round (the official recipe has no Ampere path); it was added later with a community INT4 checkpoint, see [Choosing the engine](#choosing-the-engine-llamacpp-vllm-or-strata). Strata was tested later as a third engine, see [Engine comparison](#engine-comparison-2026-12-21-llamacpp-vs-strata-and-meta-vs-unsloth-drafter).

Raw results (one JSON per run, including server timings and draft statistics) are in [`results/`](results/); `tune-d<N>-r<run>.json` are the tuning runs.

### Engine comparison 2026-12-21: llama.cpp vs Strata (and Meta vs Unsloth drafter)

Same RTX 3090 (262.5 W), `reasoning_effort: low`, 512 output tokens, 1 and 3 simultaneous streams, script [`bench/compare_engines.sh`](bench/compare_engines.sh) (results in `results/cmp-*.json`). llama.cpp: 3 slots, `CTX_PER_SLOT=auto`, `DRAFT_N_MAX` 6. Strata: 64K context, built without vision. Temperature 0 is deterministic, so it ran once; temperature 1.0 also ran once (±10% noise, see above). vLLM was not re-run (its image is not on disk; see the section above). Aggregate tok/s, per-stream in brackets for ×3:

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
- At temperature 1.0 Strata turns speculation off: 40 tok/s, about half of llama.cpp.
- Long context is similar: Strata's prefill is 7% slower, its decode at 59K depth 4% faster.
- Unsloth's drafter GGUF (99.92% of weights identical to Meta's checkpoint, against 77.57% for Meta's own GGUF) gave the same acceptance and speed at temperature 0 (within 1%). The 18% / 9% gap at temperature 1.0 is a single sampled run, within the known noise. It is the default anyway: same speed, more exact weights. With llama-benchy and the issue #35260 reproduction both drafters show the same acceptance cliff past 2,048 tokens (e.g. 218/222 accepted at 1.7K, 162/552 at 3.7K, identical counts), because both have the same 2048-token sliding window.
- Echo probe (llama.cpp issue #35260): with `reasoning_effort: low` and the chat template, the model answered instead of echoing the book text, so acceptance stayed flat (~22% on llama.cpp, 2.2–2.6 tokens per round on Strata) from 1.7K to 7.6K tokens. The acceptance cliff did not reproduce in this setup. It should only appear when the model copies text from more than 2048 tokens back (the drafter's sliding window), and Strata's drafter has the same window (W=2048).
- Recommendation: keep llama.cpp as the default. Strata only makes sense for a single user, greedy decoding, ≤64K context, highly predictable output and no JSON schema.

### Prebuilt image vs. local build

The benchmarks above were run on a locally compiled llama.cpp (`055a5ff6d`, CUDA 13, sm_86 only). The repo now uses the official prebuilt image (`server-cuda-b13499`, CUDA 12). Re-checked with the same settings using [llm-quickbench](https://github.com/bgeneto/llm-quickbench) (`quick` profile, 67 items, temperature 0):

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

### Running the comparison

```bash
bench/compare_engines.sh strata llama-meta llama-unsloth   # ~8 min per config; vllm is also accepted
```

It starts each config with `docker compose` (your `.env` is not modified) and writes `results/cmp-<config>-{t0,t1,echo,long}.json`. New `bench/bench.py` flags used by it:

- `--temperature T`: sampling temperature for the speed tests (default: the server's)
- `--echo-probe`: run only the echo-cliff probe (acceptance vs. prompt length when the model repeats book text)
- `--no-features`: skip the vision / tools / json_schema checks
- `--kinds code,prose`: which speed prompts to run (`code`, `prose` or both)

## License

Model weights: Apache 2.0 (Meta). llama.cpp: MIT. vLLM and the applied vLLM patch: Apache 2.0. INT4-vLLM checkpoint: see its model card.
