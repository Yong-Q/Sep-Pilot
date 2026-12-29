"""Exercise real loopback HTTP and the local SDK without a provider call by default."""
import http.client
import json
import os
import secrets
import socket
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest

from agents import gpt_messages_bridge as bridge


TOOL = {
    "name": "read_calibration",
    "description": "Read the current instrument calibration code for a probe.",
    "input_schema": {
        "type": "object",
        "properties": {"probe": {"type": "string", "enum": ["P7"]}},
        "required": ["probe"],
        "additionalProperties": False,
    },
}
BASE = dict(model=bridge.MODEL, max_tokens=1024, messages=[dict(role="user", content="Hello")])


def text_response(text="OK"):
    return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=text)])


def test_rejects_ambient_credentials(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "test")
    with pytest.raises(RuntimeError, match="clean SDK"):
        with bridge.local_messages_client():
            pytest.fail("must not construct a client")


def test_loopback_auth_and_errors_do_not_forward(monkeypatch):
    calls = []

    def fail(**kwargs):
        calls.append(kwargs)
        raise RuntimeError("private details")

    monkeypatch.setattr(bridge, "call_codex_model", fail)
    with bridge.local_bridge() as (url, key):
        target = urlsplit(url)
        assert target.hostname == "127.0.0.1"

        def post(extra=None, body=None, path="/v1/messages"):
            conn = http.client.HTTPConnection(target.hostname, target.port, timeout=10)
            headers = {"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
            try:
                conn.request("POST", path, json.dumps(BASE) if body is None else body, {**headers, **(extra or {})})
                response = conn.getresponse()
                raw = response.read()
                assert b"private details" not in raw and key.encode() not in raw
                assert json.loads(raw)["type"] == "error"
                assert response.getheader("cache-control") == "no-store"
                return response.status
            finally:
                conn.close()

        assert post({"x-api-key": "wrong"}) == 401
        assert post({"authorization": "Bearer secondary"}) == 401
        for header in ("origin", "host", "forwarded", "x-forwarded-for"):
            assert post({header: "example.invalid"}) == 403
        assert post({"anthropic-beta": "alpha"}) == 400
        assert post(path="/v1/messages?url=example.invalid") == 404
        assert post(path="/v1/models") == 404
        assert post(body=b"x" * (bridge.MAX_BODY + 1)) == 413
        assert post(body=b'{"model":"X","model":"Y"}') == 400
        assert not calls
        assert post() == 502
        assert len(calls) == 1 and calls[0]["model"] == bridge.MODEL
        assert key not in str(calls)
    with socket.socket() as sock:
        assert sock.connect_ex((bridge.HOST, target.port)) != 0


@pytest.mark.parametrize("patch", [
    {"model": "other-model"}, {"model": "gpt-other"}, {"stream": "yes"},
    {"max_tokens": True}, {"max_tokens": -1}, {"temperature": 0},
    {"url": "https://example.invalid"}, {"tools": [TOOL, TOOL]},
    {"tools": [{"type": "server_tool"}]}, {"tool_choice": {"type": "any"}},
    {"messages": [{"role": "assistant", "content": "prefill"}]},
    {"messages": [{"role": "user", "content": [{"type": "image"}]}]},
    {"messages": [{"role": "user", "content": [{"type": "tool_result", "content": "x", "tool_use_id": "id"}]}]},
    {"system": [{"type": "untrusted", "text": "hi"}]},
])
def test_invalid_requests_fail_closed(patch):
    with pytest.raises((TypeError, ValueError)):
        bridge._parse(json.dumps({**BASE, **patch}).encode())


def test_pending_calls_require_one_result_each():
    request = dict(BASE, messages=[
        *BASE["messages"],
        {"role": "assistant", "content": [
            dict(type="tool_use", name="read", id=key, input={}) for key in ("a", "b")
        ]},
        {"role": "user", "content": [
            dict(type="tool_result", tool_use_id=key, content="ok") for key in ("a", "b")
        ]},
    ])
    assert bridge._parse(json.dumps(request).encode())[0]["messages"] == request["messages"]
    request["messages"][-1]["content"][1]["tool_use_id"] = "a"
    with pytest.raises(ValueError):
        bridge._parse(json.dumps(request).encode())


def test_budget_never_splits_tool_inputs():
    reply = bridge._reply(text_response("有你好"), 5)
    assert reply["content"][0]["text"] == "有"
    assert reply["stop_reason"] == "max_tokens"
    block = SimpleNamespace(type="tool_use", name="read", id="a", input={"probe": "P7"})
    with pytest.raises(ValueError):
        bridge._reply(SimpleNamespace(content=[block], stop_reason="tool_use"), 1)


def exchange(client, streamed_tool=False):
    messages = [dict(role="user", content=(
        "Use read_calibration on probe P7 exactly once. When its result arrives, "
        "reply with only the returned calibration code."
    ))]
    kwargs = dict(model=bridge.MODEL, max_tokens=2048, messages=messages, tools=[TOOL])
    force = {"type": "tool", "name": TOOL["name"]}
    if streamed_tool:
        with client.messages.stream(**kwargs, tool_choice=force) as stream:
            first = stream.get_final_message()
    else:
        first = client.messages.create(**kwargs, tool_choice=force)
    assert first.stop_reason == "tool_use" and first.model == bridge.MODEL
    call, = [block for block in first.content if block.type == "tool_use"]
    # Host validation precedes the only tool this test can execute.
    assert call.name == TOOL["name"] and call.input == {"probe": "P7"}

    def read_calibration(probe):
        assert probe == "P7"
        return "CAL" + str(secrets.randbelow(900000) + 100000)

    value = read_calibration(**call.input)
    messages.extend([dict(role="assistant", content=first.content), dict(role="user", content=[
        dict(type="tool_result", tool_use_id=call.id, content=value)
    ])])
    with client.messages.stream(**kwargs) as stream:
        final = stream.get_final_message()
    assert final.model == bridge.MODEL and final.stop_reason == "end_turn"
    assert final.content[0].text.strip() == value


@pytest.mark.parametrize("streamed", [False, True])
def test_sdk_round_trip(monkeypatch, streamed):
    calls = []

    def answer(**params):
        calls.append(params)
        if len(calls) == 1:
            return SimpleNamespace(stop_reason="tool_use", content=[SimpleNamespace(
                type="tool_use", name="read_calibration", input={"probe": "P7"}, id="test_id"
            )])
        return text_response(params["messages"][-1]["content"][0]["content"])

    monkeypatch.setattr(bridge, "call_codex_model", answer)
    for name in list(os.environ):
        if name.startswith("ANTHROPIC_"):
            monkeypatch.delenv(name)
    with bridge.local_messages_client() as client:
        exchange(client, streamed)
        with pytest.raises(Exception) as err:
            client._client.get("http://example.invalid")
        assert "local Messages endpoint" in str(err.value)
    assert [c["model"] for c in calls] == [bridge.MODEL] * 2
    assert calls[1]["messages"][-1]["content"][0]["tool_use_id"] == "test_id"
    assert calls[0]["tool_choice"] == {"type": "tool", "name": "read_calibration"}


@pytest.mark.skipif(os.getenv("BIMEM_LIVE_GPT_BRIDGE") != "1", reason="requires signed-in GPT CLI")
def test_live_gpt_sdk_round_trip():
    with bridge.local_messages_client() as client:
        exchange(client)
