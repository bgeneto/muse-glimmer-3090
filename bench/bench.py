#!/usr/bin/env python3
"""Engine-agnostic OpenAI-API benchmark for Muse Glimmer 1.5.

Checks: vision, tool calling, strict json_schema, N concurrent streams,
and a long-context needle test. Writes one JSON file with everything.

usage: bench.py --url http://localhost:8080/v1 --key bench --name cfg1 \
                --streams 1,2,3 --long-tokens 240000 --out results/cfg1.json
"""
import argparse, asyncio, base64, io, json, os, random, statistics, time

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
        t0 = time.perf_counter(); t_first = None; usage = None; n_chunks = 0
        timings = None; text = []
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
                    if dl.get("content"):
                        text.append(dl["content"])
                    if dl.get("content") or dl.get("reasoning_content") or dl.get("reasoning") or dl.get("tool_calls"):
                        n_chunks += 1
                        if t_first is None:
                            t_first = time.perf_counter()
        t_end = time.perf_counter()
        toks = (usage or {}).get("completion_tokens") or n_chunks
        dec_time = t_end - (t_first or t_end)
        return {"ttft": (t_first or t_end) - t0, "wall": t_end - t0,
                "completion_tokens": toks,
                "prompt_tokens": (usage or {}).get("prompt_tokens"),
                "decode_tps": toks / dec_time if dec_time > 0 else None,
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


async def speed(cl, n, prompt, max_tokens, temperature=None):
    msgs = [{"role": "user", "content": prompt}]
    kw = {} if temperature is None else {"temperature": temperature}
    t0 = time.perf_counter()
    rs = await asyncio.gather(*[cl.stream(msgs, max_tokens=max_tokens, **kw) for _ in range(n)])
    wall = time.perf_counter() - t0
    tot = sum(r["completion_tokens"] for r in rs)
    return {"streams": n,
            "per_stream_tps": [round(r["decode_tps"], 1) for r in rs],
            "aggregate_tps": round(tot / wall, 1),
            "ttft_s": [round(r["ttft"], 2) for r in rs],
            "tokens": [r["completion_tokens"] for r in rs],
            "server_timings": [r["server_timings"] for r in rs]}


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
