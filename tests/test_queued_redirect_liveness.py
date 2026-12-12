import asyncio
from types import SimpleNamespace

import pytest

import api


@pytest.mark.parametrize("outcome", ["release", "pause", "supersede"])
def test_redirect_survives_slow_tool_and_honours_newer_control(monkeypatch, outcome):
    conv = SimpleNamespace(current_uid="reserved", interrupt_requested=False,
                           is_processing=True, queued_redirect="changed pressure")
    monkeypatch.setattr(api.session_manager, "get_user", lambda _: SimpleNamespace(
        get_conversation=lambda _: conv))
    ticks = []
    calls = []
    class SlowToolLock:
        def acquire(self, blocking=False):
            return len(ticks) >= 250
        def release(self):
            pass
    monkeypatch.setattr(api, "_get_conv_lock", lambda *args: SlowToolLock())
    async def advance(_):
        ticks.append(1)
        if len(ticks) == 245:
            if outcome == "pause":
                conv.interrupt_requested = True
            if outcome == "supersede":
                conv.current_uid = "new"
    async def run(*args, **kwargs):
        calls.append((args, kwargs))
    monkeypatch.setattr(api.asyncio, "sleep", advance)
    monkeypatch.setattr(api, "run_agent_background", run)
    asyncio.run(api._run_after_current_turn("owner", "cid", "changed pressure", "reserved",
                                           client_turn_id="client"))
    if outcome == "release":
        assert calls == [(("owner", "changed pressure", "cid"), {"client_turn_id": "client"})]
        assert conv.queued_redirect == ""
    else:
        assert not calls
        assert conv.is_processing == (outcome == "supersede")
