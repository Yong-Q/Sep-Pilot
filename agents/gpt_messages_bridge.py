"""Optional, loopback-only Messages transport for a signed-in GPT provider.

There is no tool executor or user-configurable upstream in this process.
"""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
import json
import re
import secrets
import socket
import threading
import time
import uuid

import uvicorn
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from .codex_provider import call_codex_model

MODEL = "gpt-6.2-sol"
HOST = "127.0.0.1"
MAX_BODY = 300_000
_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")


def _check(ok):
    if not ok:
        raise ValueError("Unsupported Messages request")


def _fields(value, required, optional=()):
    _check(isinstance(value, dict) and set(required) <= value.keys() <= set(required) | set(optional))


def _unique(pairs):
    obj = dict(pairs)
    _check(len(obj) == len(pairs))
    return obj


def _text(value):
    if isinstance(value, str):
        return value
    _check(isinstance(value, list) and value)
    parts = []
    for block in value:
        _fields(block, ("type", "text"))
        _check(block["type"] == "text" and isinstance(block["text"], str))
        parts.append(block["text"])
    return "\n".join(parts)


def _history(messages):
    _check(isinstance(messages, list) and 1 <= len(messages) <= 256)
    outstanding, used = set(), set()
    for index, message in enumerate(messages):
        _fields(message, ("role", "content"))
        user = index % 2 == 0
        _check(message["role"] == ("user" if user else "assistant"))
        content = message["content"]
        if isinstance(content, str):
            _check(content.strip() and not outstanding)
            continue
        _check(isinstance(content, list) and 1 <= len(content) <= 128)
        for block in content:
            _check(isinstance(block, dict))
            kind = block.get("type")
            if kind == "text":
                _check(not user or not outstanding)
                _text([block])
            elif user and kind == "tool_result":
                _fields(block, ("type", "tool_use_id", "content"), ("is_error",))
                _check(type(block.get("is_error", False)) is bool)
                _text(block["content"])
                _check(block["tool_use_id"] in outstanding)
                outstanding.remove(block["tool_use_id"])
            elif not user and kind == "tool_use":
                _fields(block, ("type", "id", "name", "input"))
                _check(_ID.fullmatch(block["id"]) and _NAME.fullmatch(block["name"]))
                _check(isinstance(block["input"], dict) and block["id"] not in used)
                used.add(block["id"])
                outstanding.add(block["id"])
            else:
                raise ValueError
        _check(not user or not outstanding)
    _check(messages[-1]["role"] == "user")


def _parse(raw):
    body = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    # Reject overflow, NaN, lone surrogates and deeply recursive payloads before dispatch.
    json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
    _fields(body, ("model", "messages", "max_tokens"), ("system", "stream", "tools", "tool_choice"))
    _check(body["model"] == MODEL and type(body.get("stream", False)) is bool)
    _check(type(body["max_tokens"]) is int and 1 <= body["max_tokens"] <= 65536)
    _history(body["messages"])
    tools = body.get("tools", [])
    _check(isinstance(tools, list) and len(tools) <= 64)
    names = set()
    for tool in tools:
        _fields(tool, ("name", "input_schema"), ("description",))
        name = tool["name"]
        _check(_NAME.fullmatch(name) and name not in names and name != "return_report_stage_data")
        names.add(name)
        _check(isinstance(tool.get("description", ""), str))
        schema = tool["input_schema"]
        _check(isinstance(schema, dict) and schema.get("type") == "object")
        _check(isinstance(schema.get("properties", {}), dict))
    choice = body.get("tool_choice", {"type": "auto"})
    if choice != {"type": "auto"}:
        _fields(choice, ("type", "name"))
        _check(choice["type"] == "tool" and choice["name"] in names)
    return dict(system=_text(body.get("system", "")), messages=body["messages"],
                tools=tools, tool_choice=choice, model=MODEL), body["max_tokens"], body.get("stream", False)


def _reply(result, budget):
    blocks = []
    stop = result.stop_reason
    _check(stop in ("tool_use", "end_turn"))
    for item in result.content:
        if item.type == "text":
            blocks.append(dict(type="text", text=item.text))
        elif item.type == "tool_use":
            blocks.append(dict(type="tool_use", id=item.id, name=item.name, input=item.input))
        else:
            raise ValueError
    _check(blocks and (stop == "tool_use") == any(b["type"] == "tool_use" for b in blocks))
    # CLI lacks token accounting. Bound the visible reply by UTF-8 bytes.
    # Never truncate or partially release a tool proposal.
    size = sum(len((b["text"] if b["type"] == "text" else json.dumps(b, ensure_ascii=False)).encode())
               for b in blocks)
    if size > budget:
        _check(stop == "end_turn")
        text = "".join(b["text"] for b in blocks).encode()[:budget].decode(errors="ignore")
        blocks = [dict(type="text", text=text)] if text else []
        stop = "max_tokens"
    return dict(id="msg_" + uuid.uuid4().hex, type="message", role="assistant", model=MODEL,
                content=blocks, stop_reason=stop, stop_sequence=None,
                usage=dict(input_tokens=0, output_tokens=0))


def _events(message):
    def event(kind, **fields):
        data = json.dumps(dict(type=kind, **fields), ensure_ascii=False, allow_nan=False)
        return f"event: {kind}\ndata: {data}\n\n"

    yield event("message_start", message=dict(message, content=[], stop_reason=None))
    for i, block in enumerate(message["content"]):
        if block["type"] == "text":
            initial = dict(block, text="")
            delta = dict(type="text_delta", text=block["text"])
        else:
            initial = dict(block, input={})
            delta = dict(type="input_json_delta", partial_json=json.dumps(block["input"], allow_nan=False))
        yield event("content_block_start", index=i, content_block=initial)
        yield event("content_block_delta", index=i, delta=delta)
        yield event("content_block_stop", index=i)
    yield event("message_delta", delta=dict(stop_reason=message["stop_reason"], stop_sequence=None),
                usage=dict(output_tokens=0))
    yield event("message_stop")


def _error(code, kind, reason):
    return JSONResponse(dict(type="error", error=dict(type=kind, message=reason)), status_code=code)


def _app(key, port):
    _check(isinstance(key, str) and re.fullmatch(r"[a-zA-Z0-9_-]{32,128}", key))
    slots = asyncio.Semaphore(2)

    async def handle(request):
        headers = request.headers
        if (not request.client or request.client.host != HOST or request.scope.get("server") != (HOST, port)
                or headers.getlist("host") != [f"{HOST}:{port}"] or "origin" in headers
                or any(k == "forwarded" or k.startswith("x-forwarded-") for k in headers)):
            return _error(403, "permission_error", "Loopback only.")
        keys = headers.getlist("x-api-key")
        if (len(keys) != 1 or not secrets.compare_digest(keys[0].encode(), key.encode())
                or "authorization" in headers):
            return _error(401, "authentication_error", "Bridge key required.")
        if (request.method != "POST" or request.scope["path"] != "/v1/messages"
                or request.scope.get("query_string")):
            return _error(404, "not_found_error", "Unsupported endpoint.")
        if (headers.get("content-type", "").split(";")[0].strip() != "application/json"
                or headers.getlist("anthropic-version") != ["2023-06-01"]
                or "anthropic-beta" in headers or "content-encoding" in headers):
            return _error(400, "invalid_request_error", "Unsupported protocol.")
        raw = bytearray()
        async for chunk in request.stream():
            if len(raw) + len(chunk) > MAX_BODY:
                return _error(413, "request_too_large", "Request too large.")
            raw.extend(chunk)
        try:
            args, limit, stream = _parse(raw)
        except (ValueError, KeyError, TypeError, RecursionError):
            return _error(400, "invalid_request_error", "Unsupported Messages request or model.")
        if slots.locked():
            return _error(429, "rate_limit_error", "Bridge is busy.")
        async with slots:
            cancelled = threading.Event()
            try:
                task = asyncio.create_task(asyncio.to_thread(
                    call_codex_model, **args, interrupted=cancelled.is_set))
                while not task.done():
                    await asyncio.wait([task], timeout=.25)
                    if await request.is_disconnected():
                        cancelled.set()
                        break
                message = _reply(await task, limit)
                if stream:
                    return Response("".join(_events(message)), media_type="text/event-stream")
                return JSONResponse(message)
            finally:
                cancelled.set()

    async def app(scope, receive, send):
        try:
            response = await handle(Request(scope, receive))
        except Exception:
            response = _error(502, "api_error", "GPT provider unavailable or unsupported reply.")
        response.headers["cache-control"] = "no-store"
        await response(scope, receive, send)

    return app


@contextmanager
def local_bridge():
    """Yield (base_url, secret) for this process. Close the port on context exit."""
    key = secrets.token_urlsafe(32)
    with socket.socket() as listener:
        listener.bind((HOST, 0))
        port = listener.getsockname()[1]
        config = uvicorn.Config(_app(key, port), host=HOST, port=port, log_config=None,
                                proxy_headers=False, access_log=False, lifespan="off",
                                interface="asgi3", ws="none", http="h11")
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, kwargs=dict(sockets=[listener]), daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 5
            while not server.started:
                if not thread.is_alive() or time.monotonic() >= deadline:
                    raise RuntimeError("Local GPT bridge did not start")
                time.sleep(.01)
            yield f"http://{HOST}:{port}", key
        finally:
            server.should_exit = True
            thread.join(timeout=185)


@contextmanager
def local_messages_client():
    """Open a short-lived local SDK client, with a fresh, process-private key."""
    from anthropic import Anthropic, DefaultHttpxClient
    import os

    # An inherited bearer credential could otherwise be sent alongside the key.
    if any(k.startswith("ANTHROPIC_") and v for k, v in os.environ.items()):
        raise RuntimeError("Use a clean SDK environment for the local bridge.")
    if any(c.__module__.split(".")[0] == "httpx2" for c in DefaultHttpxClient.mro()):
        import httpx2 as transport
    else:
        import httpx as transport

    with local_bridge() as (url, key):
        class LoopbackTransport(transport.HTTPTransport):
            def handle_request(self, request):
                if (str(request.url) != url + "/v1/messages"
                        or request.method != "POST"):
                    raise ValueError("This client can only use the local Messages endpoint")
                return super().handle_request(request)

        with DefaultHttpxClient(
            transport=LoopbackTransport(trust_env=False), trust_env=False,
            follow_redirects=False, timeout=200,
        ) as client:
            with Anthropic(base_url=url, api_key=key, http_client=client,
                           max_retries=0, timeout=200) as sdk:
                yield sdk
