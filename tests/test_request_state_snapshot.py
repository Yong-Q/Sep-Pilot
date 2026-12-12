from types import SimpleNamespace

from agents.config import AgentConfig
from agents.defns import ORCHESTRATOR
from agents.session import Session


def test_model_request_reuses_state_but_next_request_observes_new_state(tmp_path, monkeypatch):
    actor = Session(config=AgentConfig(api_key="fixture", project_root=tmp_path))
    reads = {"workflow": 0, "mailbox": 0}
    def state(key):
        reads[key] += 1
        return {}
    actor._runtime_snapshot = lambda: state("workflow")
    actor._lifecycle_store = SimpleNamespace(snapshot=lambda: state("mailbox"))
    actor.messages = [{"role": "user", "content": "What is the current evidence?"}]
    monkeypatch.setattr(actor, "_stream_api", lambda **kwargs: SimpleNamespace(
        content=[SimpleNamespace(type="text", text="ok")], stop_reason="end_turn"))
    for round_number in (1, 2):
        actor._call_api(ORCHESTRATOR)
        assert reads == {"workflow": round_number, "mailbox": round_number}
