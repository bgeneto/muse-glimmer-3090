#!/usr/bin/env python3
"""OpenAI-compatibility shim in front of Strata's glimmer_serve.py (ENGINE=strata).

glimmer_serve.py is a minimal single-threaded server: no API key, the request "model" must be
exactly "muse-glimmer", and it has no server-side sampling defaults. This proxy adds what the
other engines get from their own flags, so the same clients and benchmarks work unchanged:

  * API_KEY            -> Bearer auth on everything except /health
  * MODEL_ALIAS        -> advertised in /v1/models; any request "model" is mapped to Strata's name
  * TEMPERATURE/TOP_P/TOP_K, REASONING_EFFORT -> defaults, filled only when the request omits them
  * chat_template_kwargs.reasoning_effort -> moved to the top-level field Strata reads; other
    kwargs except enable_thinking are dropped (Strata ignores them anyway)

Streaming (SSE) is forwarded chunk by chunk. Everything else is passed through unchanged.
Env: PROXY_PORT (8080), UPSTREAM (http://127.0.0.1:18000). Needs only aiohttp.
"""
import hmac
import json
import os

import aiohttp
from aiohttp import web

UPSTREAM = os.environ.get("UPSTREAM", "http://127.0.0.1:18000").rstrip("/")
UPSTREAM_MODEL = "muse-glimmer"
ALIAS = os.environ.get("MODEL_ALIAS") or "muse-glimmer-1.5"
API_KEY = os.environ.get("API_KEY", "")
HOP = {"connection", "keep-alive", "transfer-encoding", "content-length", "content-encoding",
       "host", "upgrade", "te", "trailer", "proxy-authenticate", "proxy-authorization"}


def error(status, message, kind="invalid_request_error"):
    return web.json_response({"error": {"message": message, "type": kind, "code": status}}, status=status)


def number(name, cast):
    try:
        return cast(os.environ[name]) if os.environ.get(name) else None
    except ValueError:
        return None


DEFAULTS = {"temperature": number("TEMPERATURE", float), "top_p": number("TOP_P", float),
            "top_k": number("TOP_K", int), "reasoning_effort": os.environ.get("REASONING_EFFORT") or None}


@web.middleware
async def auth(request, handler):
    if API_KEY and request.path != "/health":
        sent = request.headers.get("Authorization", "")
        if not hmac.compare_digest(sent.encode(), f"Bearer {API_KEY}".encode()):
            return error(401, "Incorrect API key provided", "authentication_error")
    return await handler(request)


def rewrite(body):
    body["model"] = UPSTREAM_MODEL
    kwargs = body.get("chat_template_kwargs")
    if isinstance(kwargs, dict):
        if "reasoning_effort" in kwargs and body.get("reasoning_effort") is None:
            body["reasoning_effort"] = kwargs["reasoning_effort"]
        kwargs = {k: v for k, v in kwargs.items() if k == "enable_thinking"}
        if kwargs:
            body["chat_template_kwargs"] = kwargs
        else:
            del body["chat_template_kwargs"]
    for key, value in DEFAULTS.items():
        if value is not None and body.get(key) is None:
            body[key] = value
    return body


async def forward(request, data):
    """Send to the upstream and relay status, headers and body incrementally."""
    headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP | {"authorization"}}
    session = request.app["session"]
    try:
        up = await session.request(request.method, UPSTREAM + request.path_qs, data=data, headers=headers)
    except aiohttp.ClientError as exc:
        return error(502, f"Strata server unreachable: {exc}", "server_error")
    async with up:
        resp = web.StreamResponse(status=up.status, headers={
            k: v for k, v in up.headers.items() if k.lower() not in HOP})
        await resp.prepare(request)
        try:
            async for chunk in up.content.iter_any():
                await resp.write(chunk)
            await resp.write_eof()
        except (ConnectionResetError, aiohttp.ClientError):
            pass  # client left (or upstream died mid-stream); closing `up` aborts the generation
        return resp


async def chat(request):
    try:
        body = await request.json()
        if not isinstance(body, dict):
            raise ValueError
    except ValueError:
        return error(400, "expected a JSON object")
    body = rewrite(body)
    if body.get("stream"):
        return await forward(request, json.dumps(body).encode())
    # Non-stream: buffer so the model name can be shown as the alias.
    try:
        async with request.app["session"].post(UPSTREAM + "/v1/chat/completions", json=body) as up:
            raw = await up.read()
            try:
                reply = json.loads(raw)
                reply["model"] = ALIAS
                raw = json.dumps(reply, ensure_ascii=False).encode()
            except (ValueError, TypeError):
                pass
            return web.Response(body=raw, status=up.status, content_type="application/json")
    except aiohttp.ClientError as exc:
        return error(502, f"Strata server unreachable: {exc}", "server_error")


async def models(request):
    return web.json_response({"object": "list", "data": [
        {"id": ALIAS, "object": "model", "created": 0, "owned_by": "local"}]})


async def health(request):
    try:
        async with request.app["session"].get(UPSTREAM + "/health", timeout=aiohttp.ClientTimeout(total=5)) as up:
            return web.Response(body=await up.read(), status=up.status, content_type="application/json")
    except (aiohttp.ClientError, TimeoutError):
        return web.json_response({"status": "offline"}, status=503)


async def passthrough(request):
    return await forward(request, await request.read())


async def session_ctx(app):
    # Generations and long prefills can take minutes; never time out the upstream read.
    app["session"] = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_connect=10))
    yield
    await app["session"].close()


def main():
    app = web.Application(middlewares=[auth], client_max_size=64 << 20)
    app.cleanup_ctx.append(session_ctx)
    app.add_routes([web.post("/v1/chat/completions", chat), web.get("/v1/models", models),
                    web.get("/health", health), web.route("*", "/{tail:.*}", passthrough)])
    web.run_app(app, host="0.0.0.0", port=int(os.environ.get("PROXY_PORT", "8080")), access_log=None,
                handler_cancellation=True)


if __name__ == "__main__":
    main()
