#!/usr/bin/env python3
"""Engine-agnostic OpenAI-API benchmark for Muse Glimmer 1.5.

Checks: vision, tool calling, strict json_schema, N concurrent streams,
and a long-context needle test. Writes one JSON file with everything.

usage: bench.py --url http://localhost:8080/v1 --key bench --name cfg1 \
                --streams 1,2,3 --long-tokens 240000 --out results/cfg1.json
       bench.py --suite short ...   # only the public short-code suite (3 code prompts x3 + LRU sweep x8)
"""
import argparse, asyncio, base64, io, json, os, random, re, statistics, string, time

import httpx
from jsonschema import validate
from PIL import Image, ImageDraw, ImageFont

EFFORT_MODE = "both"

CODE_PROMPT = (
    "Write a complete, well-commented Python module that implements an LRU cache "
    "with TTL expiry, thread safety, and a decorator interface, followed by pytest tests."
)
PROSE_PROMPT = "Write a detailed 800-word essay on the history of the printing press."


def png_b64():
    img = Image.new("RGB", (512, 512), "white")
    d = ImageDraw.Draw(img)
    d.rectangle([60, 60, 300, 300], fill=(220, 20, 20))
    d.ellipse([280, 280, 460, 460], fill=(20, 60, 220))
    try:
        f = ImageFont.truetype("DejaVuSans-Bold.ttf", 64)
    except OSError:
        f = ImageFont.load_default(size=64)
    d.text((330, 80), "742", fill="black", font=f)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


class Client:
    def __init__(self, url, key, model, effort):
        self.url, self.model, self.effort = url.rstrip("/"), model, effort
        self.h = {"Authorization": f"Bearer {key}"}
        self.c = httpx.AsyncClient(timeout=httpx.Timeout(3600, connect=30))

    def body(self, messages, **kw):
        b = {"model": self.model, "messages": messages}
        if EFFORT_MODE in ("both", "kwargs"):
            b["chat_template_kwargs"] = {"reasoning_effort": self.effort}
        if EFFORT_MODE in ("both", "field"):
            b["reasoning_effort"] = self.effort
        b.update(kw)
        return b

    async def chat(self, messages, **kw):
        r = await self.c.post(f"{self.url}/chat/completions", headers=self.h,
                              json=self.body(messages, **kw))
        r.raise_for_status()
        return r.json()

    async def stream(self, messages, **kw):
        """Returns dict with ttft, decode tok/s, tokens, wall."""
        b = self.body(messages, stream=True,
                      stream_options={"include_usage": True}, **kw)
        t0 = time.perf_counter(); t_first = t_last = None; usage = None; n_chunks = 0
        timings = None; text = []; finish = None
        async with self.c.stream("POST", f"{self.url}/chat/completions",
                                 headers=self.h, json=b) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                j = json.loads(data)
                if j.get("usage"):
                    usage = j["usage"]
                if j.get("timings"):
                    timings = j["timings"]
                for ch in j.get("choices", []):
                    dl = ch.get("delta", {})
                    finish = ch.get("finish_reason") or finish
                    if dl.get("content"):
                        text.append(dl["content"])
                    if dl.get("content") or dl.get("reasoning_content") or dl.get("reasoning") or dl.get("tool_calls"):
                        n_chunks += 1
                        t_last = time.perf_counter()
                        if t_first is None:
                            t_first = t_last
        t_end = time.perf_counter()
        toks = (usage or {}).get("completion_tokens") or n_chunks
        dec_time = t_end - (t_first or t_end)
        return {"ttft": (t_first or t_end) - t0, "wall": t_end - t0,
                "completion_tokens": toks,
                "prompt_tokens": (usage or {}).get("prompt_tokens"),
                "decode_tps": toks / dec_time if dec_time > 0 else None,
                "decode_s": t_last - t_first if t_first else None, "finish": finish,
                "server_timings": timings, "text": "".join(text)}


async def check_vision(cl):
    msg = [{"role": "user", "content": [
        {"type": "text", "text": "What number is written in the image, and what colors are the square and the circle? Answer in one short line."},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64()}"}}]}]
    t = time.perf_counter()
    r = await cl.chat(msg, max_tokens=2048, temperature=0)
    txt = (r["choices"][0]["message"].get("content") or "").lower()
    ok = "742" in txt and "red" in txt and "blue" in txt
    return {"pass": ok, "answer": txt[:300], "seconds": round(time.perf_counter() - t, 2)}


async def check_tools(cl):
    tools = [{"type": "function", "function": {
        "name": "get_weather", "description": "Get current weather for a city",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}},
            "required": ["city", "unit"]}}},
        {"type": "function", "function": {
            "name": "get_time", "description": "Get local time for a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                           "required": ["city"]}}}]
    msgs = [{"role": "user", "content": "What's the weather in Brasilia in celsius, and what time is it in Tokyo? Use the tools."}]
    r = await cl.chat(msgs, tools=tools, max_tokens=4096, temperature=0)
    m = r["choices"][0]["message"]
    calls = m.get("tool_calls") or []
    names = sorted(c["function"]["name"] for c in calls)
    args_ok = True
    for c in calls:
        try:
            a = json.loads(c["function"]["arguments"])
            if c["function"]["name"] == "get_weather":
                args_ok &= a.get("unit") == "c" and "bras" in a.get("city", "").lower()
        except Exception:
            args_ok = False
    # round trip: feed results back, expect a final text answer
    final_ok = False
    if calls:
        msgs2 = msgs + [m] + [{"role": "tool", "tool_call_id": c.get("id", f"call_{i}"),
                               "content": json.dumps({"temp_c": 31} if c["function"]["name"] == "get_weather" else {"time": "03:14"})}
                              for i, c in enumerate(calls)]
        r2 = await cl.chat(msgs2, tools=tools, max_tokens=4096, temperature=0)
        t2 = (r2["choices"][0]["message"].get("content") or "")
        final_ok = "31" in t2 and "3:14" in t2
    return {"pass": names == ["get_time", "get_weather"] and args_ok and final_ok,
            "calls": [c["function"] for c in calls], "parallel_calls": len(calls),
            "round_trip": final_ok, "finish_reason": r["choices"][0].get("finish_reason")}


TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Get current weather for a city",
    "parameters": {"type": "object", "properties": {
        "city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}},
        "required": ["city", "unit"]}}},
    {"type": "function", "function": {
        "name": "get_time", "description": "Get local time for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                       "required": ["city"]}}}]


async def stream_tool_call(cl, city_w, city_t):
    """One streamed request; rebuilds tool_calls from the deltas (OpenAI rules: id/name once, arguments in pieces, by index)."""
    msgs = [{"role": "user", "content": f"What's the weather in {city_w} in celsius, and what time is it in {city_t}? Use the tools."}]
    b = cl.body(msgs, tools=TOOLS, max_tokens=4096, temperature=0, stream=True)
    calls, finish, n_reason, n_tool_chunks, content = {}, None, 0, 0, []
    async with cl.c.stream("POST", f"{cl.url}/chat/completions", headers=cl.h, json=b) as r:
        r.raise_for_status()
        async for line in r.aiter_lines():
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            for ch in json.loads(line[5:]).get("choices", []):
                d = ch.get("delta", {})
                n_reason += bool(d.get("reasoning_content") or d.get("reasoning"))
                content.append(d.get("content") or "")
                for tc in d.get("tool_calls") or []:
                    n_tool_chunks += 1
                    c = calls.setdefault(tc.get("index", 0), {"id": None, "name": "", "arguments": ""})
                    c["id"] = c["id"] or tc.get("id")
                    fn = tc.get("function") or {}
                    c["name"] += fn.get("name") or ""
                    c["arguments"] += fn.get("arguments") or ""
                finish = ch.get("finish_reason") or finish
    got, ok = {}, True
    for c in calls.values():
        try:
            got[c["name"]] = json.loads(c["arguments"])
        except Exception:
            ok = False
    ok &= sorted(got) == ["get_time", "get_weather"] and all(c["id"] for c in calls.values())
    ok &= city_w.lower()[:4] in got.get("get_weather", {}).get("city", "").lower() and got.get("get_weather", {}).get("unit") == "c"
    ok &= city_t.lower()[:4] in got.get("get_time", {}).get("city", "").lower()
    ok &= finish == "tool_calls"
    return {"pass": ok, "calls": got, "finish_reason": finish, "tool_delta_chunks": n_tool_chunks,
            "reasoning_chunks": n_reason, "content": "".join(content)[:200]}


async def check_tools_stream(cl, n=3):
    """n concurrent streamed tool-call requests with different cities (parallel streams + streamed tool calls)."""
    pairs = [("Brasilia", "Tokyo"), ("Lisbon", "Sydney"), ("Nairobi", "Toronto"), ("Oslo", "Lima")]
    t = time.perf_counter()
    rs = await asyncio.gather(*[stream_tool_call(cl, *pairs[i % len(pairs)]) for i in range(n)])
    return {"pass": all(r["pass"] for r in rs), "streams": n, "seconds": round(time.perf_counter() - t, 2), "runs": rs}


async def check_json(cl):
    schema = {"type": "object", "additionalProperties": False,
              "properties": {"name": {"type": "string"},
                             "primes": {"type": "array", "items": {"type": "integer"}, "minItems": 5, "maxItems": 5},
                             "ok": {"type": "boolean"}},
              "required": ["name", "primes", "ok"]}
    rf = {"type": "json_schema", "json_schema": {"name": "answer", "strict": True, "schema": schema}}
    res = []
    for _ in range(3):
        r = await cl.chat([{"role": "user", "content": "Give a name for a cat, the first five primes, and ok=true. Do not use markdown."}],
                          response_format=rf, max_tokens=4096, temperature=1.0)
        txt = r["choices"][0]["message"].get("content") or ""
        try:
            validate(json.loads(txt), schema); res.append(True)
        except Exception:
            res.append(False)
    return {"pass": all(res), "runs": res, "last": txt[:200]}


SPEC_METRICS = {"drafts": "vllm:spec_decode_num_drafts", "drafted": "vllm:spec_decode_num_draft_tokens",
                "accepted": "vllm:spec_decode_num_accepted_tokens"}


async def spec_counters(cl):
    """vLLM speculative-decoding Prometheus counters (summed over label sets) or None."""
    root = cl.url[:-3] if cl.url.endswith("/v1") else cl.url
    try:
        r = await cl.c.get(f"{root}/metrics", headers=cl.h, timeout=10)
        if r.status_code != 200:
            return None
        vals = {}
        for line in r.text.splitlines():
            m = re.match(r"[^\s{#]+", line)
            for k, base in SPEC_METRICS.items():
                if m and m.group() in (base, base + "_total"):
                    vals[k] = vals.get(k, 0) + float(line.rsplit(None, 1)[-1])
        return vals or None
    except Exception:
        return None


def spec_stats(before, after, rs, streams=1):
    """Draft acceptance and tokens/ms per decoding step over a group of requests (None if unavailable)."""
    d = {k: after[k] - (before or {}).get(k, 0) for k in after} if after else {}
    if not any(d.values()):
        tm = [r.get("server_timings") or {} for r in rs]
        d = ({"drafted": sum(t.get("draft_n") or 0 for t in tm),
              "accepted": sum(t.get("draft_n_accepted") or 0 for t in tm)}
             if any("draft_n" in t for t in tm) else {})
    if not d:
        return None
    drafts, drafted, acc = d.get("drafts"), d.get("drafted"), d.get("accepted")
    toks = sum(r["completion_tokens"] for r in rs)
    dec = sum(r["decode_s"] or 0 for r in rs)
    return {"drafts": int(drafts) if drafts is not None else None,
            "accepted": int(acc) if acc is not None else None,
            "drafted": int(drafted) if drafted is not None else None,
            "acceptance": round(acc / drafted, 4) if drafted and acc is not None else None,
            "tokens_per_step": round(toks / drafts, 3) if drafts else None,
            "ms_per_step": round(1000 * dec / drafts, 2) if drafts and streams == 1 else None}


async def speed(cl, n, prompt, max_tokens, temperature=None):
    msgs = [{"role": "user", "content": prompt}]
    kw = {} if temperature is None else {"temperature": temperature}
    before = await spec_counters(cl)
    t0 = time.perf_counter()
    rs = await asyncio.gather(*[cl.stream(msgs, max_tokens=max_tokens, **kw) for _ in range(n)])
    wall = time.perf_counter() - t0
    spec = spec_stats(before, await spec_counters(cl), rs, n)
    tot = sum(r["completion_tokens"] for r in rs)
    return {"streams": n,
            "per_stream_tps": [round(r["decode_tps"], 1) for r in rs],
            "aggregate_tps": round(tot / wall, 1),
            "ttft_s": [round(r["ttft"], 2) for r in rs],
            "tokens": [r["completion_tokens"] for r in rs],
            "server_timings": [r["server_timings"] for r in rs], "spec": spec}


# Prompts, seeds and tag scheme from Cesar7220/Muse-Glimmer-1.5-30B-RTX3090 bench/paired.py (Apache-2.0)
SHORT_CODE = {
    "merge_intervals": (
        "Write a Python function merge_intervals(intervals) that takes a list of [start, end] pairs, merges "
        "overlapping or touching intervals, and returns the merged list sorted by start. Code only."
    ),
    "lru_cache": (
        "Write a Python class LRUCache(capacity) with get(key) (returns -1 if missing) and put(key, value), O(1) "
        "operations using OrderedDict. Code only, no tests."
    ),
    "roman_to_int": (
        "Write a Python function roman_to_int(s) that converts a Roman numeral string to an integer. Code only."
    ),
}
SHORT_SWEEP = (
    "Write a Python class LRUCache(capacity) with get(key) and put(key, value), O(1) operations using "
    "OrderedDict, plus 5 pytest tests. Code only."
)


async def short_req(cl, prompt, seed, temp, max_tokens=2048):
    r = await cl.stream([{"role": "user", "content": prompt}], max_tokens=max_tokens, temperature=temp,
                        top_p=0.95, top_k=64, seed=seed)
    ct, dt = r["completion_tokens"], r["decode_s"]
    return {"seed": seed, "ttft": round(r["ttft"], 3), "completion_tokens": ct, "wall": round(r["wall"], 3),
            "decode_s": dt, "decode_tps": (ct - 1) / dt if dt and ct > 1 else None,
            "finish_reason": r["finish"], "server_timings": r["server_timings"]}


async def short_group(cl, name, reqs, temp, max_tokens=2048):
    before, recs = await spec_counters(cl), []
    for nm, prompt, seed in reqs:
        r = await short_req(cl, prompt, seed, temp, max_tokens)
        r["name"] = nm; recs.append(r)
        print(f"  {name} {nm} seed={seed} tokens={r['completion_tokens']} ttft={r['ttft']}s "
              f"decode={r['decode_tps'] and round(r['decode_tps'], 1)} tok/s finish={r['finish_reason']}", flush=True)
    spec = spec_stats(before, await spec_counters(cl), recs)
    ok = [r for r in recs if r["decode_tps"]]
    tps = [r["decode_tps"] for r in ok]
    g = {"n": len(recs), "median_decode": round(statistics.median(tps), 1) if tps else None,
         "pooled_decode": round(sum(r["completion_tokens"] - 1 for r in ok) / sum(r["decode_s"] for r in ok), 1) if ok else None,
         "min": round(min(tps), 1) if tps else None, "max": round(max(tps), 1) if tps else None,
         "wall_tps": round(sum(r["completion_tokens"] for r in recs) / sum(r["wall"] for r in recs), 1),
         "median_ttft": round(statistics.median(r["ttft"] for r in recs), 3), "n_over_300": sum(x > 300 for x in tps),
         "spec": spec, "requests": recs}
    for r in recs:
        r["decode_tps"] = r["decode_tps"] and round(r["decode_tps"], 2)
        r["decode_s"] = r["decode_s"] and round(r["decode_s"], 4)
    s = spec or {}
    print(f"{name}: n={g['n']} median={g['median_decode']} pooled={g['pooled_decode']} min={g['min']} "
          f"max={g['max']} wall={g['wall_tps']} tok/s ttft={g['median_ttft']}s >300={g['n_over_300']} "
          f"| tok/step={s.get('tokens_per_step')} ms/step={s.get('ms_per_step')} accept={s.get('acceptance')}", flush=True)
    return g


async def short_suite(cl, temp, seed, code_repeats=3, sweep_repeats=8):
    await short_req(cl, "Reply with exactly one word: ready.", seed, temp, max_tokens=64)  # excluded warmup
    code = [(nm, p, seed + (rep - 1) * 6 + i) for rep in range(1, code_repeats + 1)
            for i, (nm, p) in enumerate(SHORT_CODE.items())]
    tags = random.Random(seed).sample(range(26 ** 8), sweep_repeats)
    sweep = [("sweep_lru_cache", "[req %s] %s" % ("".join(string.ascii_lowercase[t // 26 ** d % 26] for d in range(8)), SHORT_SWEEP),
              seed + rep) for rep, t in enumerate(tags)]
    return {"temperature": temp, "seed": seed, "code": await short_group(cl, "short/code", code, temp),
            "sweep": await short_group(cl, "short/sweep", sweep, temp)}


# Everyday use: long answers with reasoning, meant for --effort xhigh --temperature 1 (sampled, so several seeds)
REAL = {
    "code": {
        "module": CODE_PROMPT,
        "bugfix": (
            "This asyncio worker pool sometimes hangs on shutdown and loses jobs when a handler raises. Find every bug, "
            "explain each one briefly, then give a corrected version with type hints and pytest tests.\n\n"
            "class Pool:\n    def __init__(self, n, handler):\n        self.q = asyncio.Queue()\n        self.handler = handler\n"
            "        self.workers = [asyncio.create_task(self.run()) for _ in range(n)]\n    async def run(self):\n"
            "        while True:\n            job = await self.q.get()\n            await self.handler(job)\n"
            "            self.q.task_done()\n    async def close(self):\n        await self.q.join()\n"
            "        for w in self.workers:\n            w.cancel()\n"
        ),
    },
    "prose": {
        "essay": PROSE_PROMPT,
        "explain_pt": (
            "Explique para um aluno de graduação como funciona a decodificação especulativa em modelos de linguagem: "
            "a ideia, por que ela não altera a distribuição de saída, quando ela ajuda e quando atrapalha."
        ),
    },
}


async def real_suite(cl, temp, seed, max_tokens, seeds=3):
    await short_req(cl, "Reply with exactly one word: ready.", seed, temp, max_tokens=64)  # excluded warmup
    out = {"temperature": temp, "seed": seed, "effort": cl.effort, "max_tokens": max_tokens}
    for kind, prompts in REAL.items():
        reqs = [(nm, p, seed + i) for i in range(seeds) for nm, p in prompts.items()]
        out[kind] = await short_group(cl, f"real/{kind}", reqs, temp, max_tokens)
    return out


async def long_ctx(cl, target_tokens):
    random.seed(7)
    words = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike "
             "november oscar papa quebec romeo sierra tango uniform victor whiskey xray").split()
    # ~1.3 tokens/word for this vocabulary; refined by the reported prompt_tokens
    n_words = int(target_tokens / 1.70)
    body = [" ".join(random.choice(words) for _ in range(12)) + "." for _ in range(n_words // 12)]
    needle = "The secret launch code is PELICAN-4471."
    body.insert(int(len(body) * 0.37), needle)
    text = "\n".join(body)
    msgs = [{"role": "user", "content": text + "\n\nWhat is the secret launch code? Reply with the code only."}]
    r = await cl.stream(msgs, max_tokens=2048, temperature=0)
    st = r.get("server_timings") or {}
    pt = r["prompt_tokens"] or st.get("prompt_n")
    return {"prompt_tokens": pt, "ttft_s": round(r["ttft"], 1),
            "prefill_tps": round(pt / r["ttft"], 0) if pt else None,
            "decode_tps_at_depth": round(r["decode_tps"] or 0, 1),
            "needle_found": "PELICAN-4471" in r["text"], "answer": r["text"][-200:],
            "server_timings": st}


async def echo_probe(cl, cache):
    """Echo cliff (llama.cpp #35260): decode tps on verbatim book text as the prompt grows."""
    if not os.path.exists(cache):
        r = await cl.c.get("https://www.gutenberg.org/files/1661/1661-0.txt", follow_redirects=True)
        r.raise_for_status(); open(cache, "wb").write(r.content)
    text = open(cache, encoding="utf-8", errors="replace").read()
    res = []
    for extra in (0, 8000, 24000):
        body = text[300000 - 6000 - extra:300000]
        r = await cl.stream([{"role": "user", "content": body}], max_tokens=256, temperature=0)
        st = r.get("server_timings") or {}
        res.append({"extra_chars": extra, "prompt_tokens": r["prompt_tokens"] or st.get("prompt_n"),
                    "decode_tps": round(r["decode_tps"], 1) if r["decode_tps"] else None,
                    "completion_tokens": r["completion_tokens"],
                    "draft_n": st.get("draft_n"), "draft_n_accepted": st.get("draft_n_accepted"),
                    "server_timings": st})
        print("echo_probe", json.dumps(res[-1])[:400], flush=True)
    return res


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8080/v1")
    ap.add_argument("--key", default="bench")
    ap.add_argument("--model", default="muse-glimmer-1.5")
    ap.add_argument("--name", required=True)
    ap.add_argument("--streams", default="1,2,3")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--long-tokens", type=int, default=240000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only-long", action="store_true")
    ap.add_argument("--effort-mode", default="both", choices=["both", "kwargs", "field", "none"])
    ap.add_argument("--temperature", type=float, default=None,
                    help="sampling temperature for the speed runs (default: server default)")
    ap.add_argument("--echo-probe", action="store_true", help="run only the echo-cliff probe")
    ap.add_argument("--no-features", action="store_true", help="skip the vision/tools/json_schema checks")
    ap.add_argument("--kinds", default="code,prose", help="speed prompts to run: code, prose or both")
    ap.add_argument("--suite", default="repo", choices=["repo", "short", "real"],
                    help="short: only the public short-code suite (paired.py prompts, sequential, temperature default 1.0); "
                         "real: long sampled answers, use with --effort xhigh")
    ap.add_argument("--seed", type=int, default=42, help="base seed of --suite short/real")
    ap.add_argument("--tool-streams", type=int, default=3, help="concurrent streamed tool-call requests in the tools_stream check")
    a = ap.parse_args()
    global EFFORT_MODE
    EFFORT_MODE = a.effort_mode
    cl = Client(a.url, a.key, a.model, a.effort)
    out = {"name": a.name, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
           "temperature": a.temperature}

    async def safe(k, coro):
        try:
            out[k] = await coro
        except Exception as e:  # keep going; record the failure
            out[k] = {"pass": False, "error": repr(e)[:500]}
        print(k, json.dumps(out[k])[:400], flush=True)

    if a.suite == "short":
        await safe("short", short_suite(cl, 1.0 if a.temperature is None else a.temperature, a.seed))
        json.dump(out, open(a.out, "w"), indent=2)
        await cl.c.aclose(); return
    if a.suite == "real":
        await safe("real", real_suite(cl, 1.0 if a.temperature is None else a.temperature, a.seed, a.max_tokens))
        json.dump(out, open(a.out, "w"), indent=2)
        await cl.c.aclose(); return
    if a.echo_probe:
        cache = os.path.join(os.path.dirname(os.path.abspath(a.out)), "pg1661.txt")
        await safe("echo_probe", echo_probe(cl, cache))
        json.dump(out, open(a.out, "w"), indent=2)
        await cl.c.aclose(); return
    if a.only_long:
        await safe("long_context", long_ctx(cl, a.long_tokens))
        old = json.load(open(a.out)) if __import__("os").path.exists(a.out) else {}
        old["long_context"] = out["long_context"]; json.dump(old, open(a.out, "w"), indent=2)
        await cl.c.aclose(); return
    if not a.no_features:
        await safe("vision", check_vision(cl))
        await safe("tools", check_tools(cl))
        await safe("tools_stream", check_tools_stream(cl, a.tool_streams))
        await safe("json_schema", check_json(cl))
    await cl.stream([{"role": "user", "content": "hi"}], max_tokens=32)  # warmup
    out["speed"] = {}
    kinds = a.kinds.split(",")
    for kind, prompt in [(k, p) for k, p in (("code", CODE_PROMPT), ("prose", PROSE_PROMPT)) if k in kinds]:
        for n in [int(x) for x in a.streams.split(",")]:
            await safe(f"_{kind}{n}", speed(cl, n, prompt, a.max_tokens, a.temperature))
            out["speed"][f"{kind}_x{n}"] = out.pop(f"_{kind}{n}")
    if a.long_tokens:
        await safe("long_context", long_ctx(cl, a.long_tokens))
    json.dump(out, open(a.out, "w"), indent=2)
    await cl.c.aclose()


if __name__ == "__main__":
    asyncio.run(main())
