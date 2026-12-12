import json
from types import SimpleNamespace

from agents.config import AgentConfig
from agents.defns import ANALYST, COMMUNICATOR
from agents.session import Session


def make_session(tmp_path):
    return Session(config=AgentConfig(api_key="test", project_root=tmp_path))


def test_compressed_middle_keeps_dialogue_alongside_receipts(tmp_path):
    session = make_session(tmp_path)
    messages = [
        {"role": "user", "content": "Opening question"},
        {"role": "assistant", "content": "Opening answer"},
        {"role": "assistant", "content": [
            {"type": "text", "text": "The uncertainty is unknown."},
            {"type": "tool_use", "id": "c1", "name": "read_file", "input": {}},
        ]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "c1", "content": "RAW_LOG_DO_NOT_SUMMARIZE"},
            {"type": "text", "text": "Please keep the pressure at 2 bar."},
        ]},
    ] + [{"role": "user" if i % 2 == 0 else "assistant", "content": str(i)} for i in range(12)]
    summary = session._trim_messages(messages, max_tokens=1)[2]["content"]
    assert "Please keep the pressure at 2 bar." in summary
    assert "The uncertainty is unknown." in summary
    assert "RAW_LOG_DO_NOT_SUMMARIZE" not in summary
    assert "1 个工具调用" in summary


def test_orphan_receipt_at_trim_boundary_keeps_user_text(tmp_path):
    session = make_session(tmp_path)
    reply = {"type": "text", "text": "Use the original structure."}
    messages = [{"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "trimmed", "content": "old"},
        reply,
    ]}]
    assert session._pair_trimmed_blocks(messages) == [{"role": "user", "content": [reply]}]
    assert len(messages[0]["content"]) == 2


def test_recipient_recovers_directed_handoff_after_checkpoint(tmp_path, monkeypatch):
    s = make_session(tmp_path)
    s._set_control_source("read only")
    args = {"task": "Summarize", "context": "CSV B contains baseline batch 17."}
    s.memory.record_tool_call("lead-orchestrator", "handoff_to_analyst", args, "Delegating")
    s._remember_handoff("analyst", s.memory.tool_call_log[-1])
    restored = make_session(tmp_path)
    assert restored.import_state(s.export_state())
    payloads = []
    def capture(**kwargs):
        payloads.append(json.dumps(kwargs['messages']))
        return SimpleNamespace(content=[SimpleNamespace(type='text', text='OK')], stop_reason='end_turn')
    monkeypatch.setattr(restored, "_stream_api", capture)
    restored.messages = [{"role": "user", "content": "Continue."}]
    restored._call_api(ANALYST)
    assert args["context"] in payloads[-1]
    from agents.watch_context import set_context, clear_context
    set_context("another", "session")
    try:
        restored._call_api(ANALYST)
        assert args["context"] not in payloads[-1]
    finally:
        clear_context()
    restored._call_api(COMMUNICATOR)
    assert args["context"] not in payloads[-1]
    restored._set_control_source("a different task")
    restored._call_api(ANALYST)
    assert args["context"] not in payloads[-1]


def test_real_handoff_dispatch_keeps_context_beyond_tool_history(tmp_path, monkeypatch):
    from anthropic.types import TextBlock, ToolUseBlock
    from agents.agent import Agent
    from agents.defns import handoff_to_analyst

    s = make_session(tmp_path)
    s._set_control_source("check this result")
    s.messages = [{"role": "user", "content": "Check this result."}]
    lead = Agent(name="lead-orchestrator", functions=[handoff_to_analyst])
    args = {"task": "Compare the existing runs", "context": "The reference run is B; its final block was discarded."}
    received = []
    snapshots = []
    s._on_checkpoint = lambda state, reason: snapshots.append((reason, state))
    def next_turn(actor):
        if not received and actor.name == "lead-orchestrator":
            return SimpleNamespace(content=[ToolUseBlock(type="tool_use", id="native-handoff",
                name="handoff_to_analyst", input=args)])
        if actor.name == "analyst":
            received.append(s._handoff_context(actor.name))
        return SimpleNamespace(content=[TextBlock(type="text", text="Checked the task context.")])
    monkeypatch.setattr(s, "_call_api", next_turn)
    s._execute_loop(lead, max_rounds=4)
    assert len(received) == 1 and args["context"] in received[0]
    assert s.memory.tool_call_log[0]["call_id"] in received[0]
    assert s.memory.agent_history.count("lead-orchestrator → analyst") == 1
    next_state = next(state for reason, state in snapshots if reason == 'after_batch_recovery')
    assert next_state['current_agent'] == 'analyst'
    resumed = make_session(tmp_path)
    assert resumed.import_state(next_state)
    assert resumed.current_agent.name == 'analyst'
    assert args['context'] in resumed._handoff_context(resumed.current_agent.name)
