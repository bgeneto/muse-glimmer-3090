# Muse Glimmer 1.5 30B on a single RTX 3090

A self-contained Docker setup that serves Meta's **Muse Glimmer 1.5 30B** on one 24 GB RTX 3090 with:

- **3 concurrent streams × 256K context each** (786,432-token KV pool, q8_0)
- **Vision** (image input; encoder on CPU so it costs 0 VRAM)
- **Tool calling** (parallel calls + tool-result round trip)
- **Structured output** (strict `json_schema`, grammar-enforced)
- **DFlash-2 speculative decoding** with Meta's official drafter, tuned for this card
- **~113 tok/s single stream and ~176 tok/s aggregate with 3 streams on code** (sampling at temperature 1.0, on a power-limited 262.5 W card)
- OpenAI-compatible API with an API key

It is the winner of a head-to-head benchmark on the same machine (full report below): **llama.cpp** with **Meta's official INT4 (QAT) Q4_K GGUF**, beating Magnitude 0.3.41 and a 3-bit IQ3_XXS quant.

## Quick start

```bash
git clone https://github.com/bgeneto/muse-glimmer-3090.git
cd muse-glimmer-3090
cp .env.example .env        # set API_KEY, and anything else you want to change
docker compose up -d        # pulls the prebuilt llama.cpp image (~4 GB) and the models (~19 GB) on first run
docker compose logs -f llama  # wait for "server is listening"
```

Requirements: Linux or WSL2, a recent NVIDIA driver (CUDA 12.8+), Docker with the NVIDIA Container Toolkit, ~25 GB of disk. Nothing is compiled: the server is the official prebuilt `ghcr.io/ggml-org/llama.cpp:server-cuda` image, pinned to the benchmarked build (b13499).

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer $API_KEY" -H "Content-Type: application/json" \
  -d '{"model":"muse-glimmer-1.5","reasoning_effort":"high",
       "messages":[{"role":"user","content":"Write a binary search in Rust."}]}'
```

- Base URL: `http://HOST:8080/v1` · model name: `muse-glimmer-1.5` (`MODEL_ALIAS`)
- Reasoning: `reasoning_effort` = `low` | `medium` | `high` | `xhigh` (model default `xhigh`). Use `high`/`xhigh` for coding and agents, `low` for snappy replies.
- Images: standard OpenAI `image_url` content parts (data URIs work).
- Metrics: `http://HOST:8080/metrics` (Prometheus), slots: `/slots`.

## Configuration (`.env`)

| Variable | Default | What it does |
|---|---|---|
| `API_KEY` | `change-me` | Bearer key; empty disables auth |
| `PORT` / `BIND_ADDR` | `8080` / `0.0.0.0` | Published port / interface (`127.0.0.1` = local only) |
| `PARALLEL` | `3` | Concurrent streams (slots) |
| `CTX_PER_SLOT` | `262144` | Context per stream; KV pool = `PARALLEL × CTX_PER_SLOT` |
| `KV_TYPE` | `q8_0` | KV cache type (`f16`, `q8_0`, `q4_0`) |
| `KV_UNIFIED` | `off` | `on` = one shared KV pool and prompt sharing between slots |
| `VISION` | `on` | Load the vision encoder (`off` saves ~1.7 GB of RAM and startup time) |
| `VISION_ON_GPU` | `off` | `on` = faster image encoding but ~1.7 GB VRAM; won't fit with 3 × 256K |
| `IMAGE_MAX_TOKENS` | `4096` | Max tokens per image |
| `REASONING_EFFORT` | empty | Default effort for requests that don't send one (`low`…`xhigh`); empty = model default, `xhigh` for Glimmer 1.5. A request's own `reasoning_effort` wins |
| `DRAFT` / `DRAFT_N_MAX` | `on` / `6` | DFlash-2 drafter and max drafted tokens per step |
| `TEMPERATURE` / `TOP_P` / `TOP_K` | `1.0` / `0.95` / `64` | Server-side default sampling (Meta's recommendation); requests can override |
| `GPU_ID` | `0` | GPU to use |
| `MODELS_DIR` | `./models` | Where the GGUF files live |
| `LLAMA_IMAGE` | `ghcr.io/ggml-org/llama.cpp:server-cuda-b13499` | Prebuilt llama.cpp image; use `…:server-cuda` for the latest build |
| `EXTRA_ARGS` | — | Appended verbatim to `llama-server` |

**VRAM budget** (peak, including ~0.9 GB used by the Windows desktop on this machine): 3 × 256K → **24.2 GB of 24.6 GB**; 2 × 256K → 22.3 GB. If you get out-of-memory errors (for example, a monitor on the same card), use `PARALLEL=2` or `CTX_PER_SLOT=196608`.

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
| **6 (default here)** | **113** (112–113) | **160** (158–164) | **176** (175–177) | 61 | 89 | 102 | 47% / 18% |
| 4 | 96 (95–98) | 113 (90–136) | 170 (166–174) | 63 | 89 | 113 | 55% / 27% |
| 3 (1 run) | 90 | 139 | 161 | 64 | 94 | 115 | 62% / 36% |

`6` is the best setting for code (+21% single stream, +34% with 3 streams over `15`) and close to the best for prose; `4` is slightly better if you mostly generate prose. All features passed in every tuning run. If you use greedy decoding (temperature 0), acceptance goes up and a longer draft may pay off again.

### Findings

- **llama.cpp + Meta's Q4_K wins.** With the tuned drafter: 113 tok/s single stream and 176 tok/s aggregate on code with 3 streams. It is the only engine that passed every check, it scales with concurrency (136 tok/s aggregate on code with 3 streams vs 96 for Magnitude), and it prefills long prompts 33% faster.
- **Magnitude** reached a similar single-stream speed (97 tok/s code) but its aggregate throughput stays flat at 96–101 tok/s as streams are added (no gain from batching), and its vision path misread the test image in all 4 runs with the same projector file that llama.cpp read correctly every time. Its published 159 tok/s on an RTX 3090 was a single stream on a 4K coding prompt on their machine; this card is power-limited to 262.5 W.
- **Magnitude's IQ3_XXS quant** (11.3 GB) frees ~3.5 GB of VRAM but decodes roughly 15–30% slower than Q4_K on Ampere (IQ-quant dequantization costs more compute), so the extra memory isn't worth it here.
- **Speculative decoding**: with Meta's suggested 15 draft tokens, only 19% (code) and 7% (prose) of drafted tokens were accepted at temperature 1.0. Cutting it to 6 raised acceptance to 47% / 18% and throughput by 21–37%. Code is still ~1.8× faster than prose because it is more predictable.
- **Power limit**: this RTX 3090 is capped at 262.5 W. At the default 350–390 W expect noticeably higher numbers.
- Not tested: vLLM (needs about 21 GB for weights + drafter + BF16 vision on one card, leaving no room for 256K), and Strata forks (no vision or tool calling on their Glimmer 1.5 servers).

Raw results (one JSON per run, including server timings and draft statistics) are in [`results/`](results/); `tune-d<N>-r<run>.json` are the tuning runs.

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

Not needed and not faster: the prebuilt image already contains kernels for the RTX 3090 (sm_86), and every gain measured here comes from runtime settings (drafter length, KV type, slots, vision on CPU). Build only if you want to pin an arbitrary commit or apply patches:

```bash
docker compose -f compose.yaml -f compose.build.yaml up -d --build
```

## Reproduce

```bash
bench/run_bench.sh my-run     # against the running server; writes results/my-run.json
```

Set `LONG_TOKENS=0` to skip the 5-minute long-context test.

## License

Model weights: Apache 2.0 (Meta). llama.cpp: MIT.
