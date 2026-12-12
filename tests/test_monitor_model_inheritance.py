from types import SimpleNamespace

from agents.config import AgentConfig
from agents.defns import MONITOR
from agents.session import Session


def test_monitor_uses_configured_proxy_model(tmp_path, monkeypatch):
    config = AgentConfig(project_root=tmp_path, api_key="fixture", model="configured-proxy-model")
    actor = Session(config=config)
    actor.messages = [{"role": "user", "content": "Show job status."}]
    sent = {}
    def capture(**kwargs):
        sent.update(kwargs)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text="ok")], stop_reason="end_turn")
    monkeypatch.setattr(actor, "_stream_api", capture)
    actor._call_api(MONITOR)
    assert sent["model"] == config.model
