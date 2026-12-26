import base64
import json
import subprocess

import pytest

from agents import codex_provider as provider


def events(payload):
    return [
        {"type": "thread.started", "thread_id": "abc-123"},
        {"type": "turn.started"},
        {"type": "item.completed", "item": {"type": "agent_message", "id": "item_0",
                                           "text": "working"}},
        {"type": "item.completed", "item": {"type": "agent_message", "id": "item_1",
                                           "text": json.dumps(payload)}},
        {"type": "turn.completed"},
    ]


def stream(records):
    return "\n".join(map(json.dumps, records))


def test_cli_binds_actual_final_message_and_attaches_image(monkeypatch):
    payload = {"text": "Result", "tool_calls": []}
    png = b"\x89PNG\r\n\x1a\nfixture"
    source = {"type": "base64", "media_type": "image/png",
              "data": base64.b64encode(png).decode("ascii")}
    messages = [{"role": "user", "content": [{"type": "image", "source": source}]}]
    monkeypatch.setattr(provider, "_isolated_command", lambda root, model: ["codex", "exec", "-"])

    def invoke(command, **kwargs):
        root = kwargs["cwd"]
        assert command[-3:] == ["--image", "/work/image-0.png", "-"]
        assert (root / "image-0.png").read_bytes() == png
        assert source["data"] not in kwargs["input"]
        assert "Attached PNG image 1" in kwargs["input"]
        (root / "answer.json").write_text(json.dumps(payload))
        return subprocess.CompletedProcess(command, 0, stream(events(payload)), "")

    monkeypatch.setattr(provider, "_invoke_cli", invoke)
    result = provider.call_codex_model("Review", messages, [])
    assert result.id == "codex:abc-123:item_1"
    assert messages[0]["content"][0]["source"] == source


@pytest.mark.parametrize("invalid", ["mismatch", "unfinished", "unscoped", "failed", "malformed"])
def test_cli_cannot_attribute_an_unrelated_answer(invalid):
    payload = {"text": "Result", "tool_calls": []}
    records = events(payload)
    if invalid == "mismatch":
        records[-2]["item"]["text"] = '{"text":"private"}'
    elif invalid == "unfinished":
        records.pop()
    elif invalid == "unscoped":
        records.pop(0)
    elif invalid == "failed":
        records[-1]["type"] = "turn.failed"
    else:
        records[-2]["item"]["id"] = "private\ntext"
    with pytest.raises(provider.CodexProviderError, match="provenance") as exc:
        provider._response_identity(stream(records), payload)
    assert "private" not in str(exc.value)


def test_binary_image_budget_does_not_consume_text_budget():
    from agents.request_budget import ensure_request_budget, project_attachments
    png = bytes.fromhex("89504e470d0a1a0a") + bytes(512 * 1024)
    source = dict(type="base64", media_type="image/png", data=base64.b64encode(png).decode())
    message = dict(role="user", content=[dict(type="image", source=source)])
    original = json.dumps(message)
    assert ensure_request_budget({"messages": [message]}) < 300
    assert json.dumps(message) == original
    assert project_attachments([message], for_cli=True)[1] == [png]
    with pytest.raises(ValueError):
        ensure_request_budget({"messages": [message] * 9})
    with pytest.raises(ValueError):
        ensure_request_budget({"messages": [message], "system": "x" * 300000})
