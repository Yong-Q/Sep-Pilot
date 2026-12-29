from types import SimpleNamespace
import pytest
from agents import stream_deadline as sd
from agents.config import AgentConfig
from agents.agent import Agent
from agents.session import Session


def test_heartbeat_timeout_and_active_stream(monkeypatch):
    clock=[0]
    monkeypatch.setattr(sd,'time',SimpleNamespace(monotonic=lambda:clock[0]))
    decoder=sd.ProgressClient(api_key='test')._make_sse_decoder()
    decoder.seconds=15
    def incoming(progress):
        for i in range(6):
            clock[0]+=7
            yield b'event: content_block_delta\ndata: {}\n\n' if progress else b': keep-alive\n\n'
    with pytest.raises(sd.StreamIdleTimeout):
        list(decoder.iter_bytes(incoming(False)))
    assert clock[0]==21
    assert len(list(decoder.iter_bytes(incoming(True))))==6


def test_timeout_preserves_original_question_and_does_not_dispatch(tmp_path,monkeypatch):
    s=Session(config=AgentConfig(api_key='test',project_root=tmp_path))
    s.messages=[dict(role='user',content='measure')]
    calls=[]
    def fail(**kwargs):
        calls.append(1)
        raise sd.StreamIdleTimeout()
    s._stream_api=fail
    reply=s._execute_loop(Agent(name='lead-orchestrator',instructions='',functions=[]))
    assert len(calls)==1 and '没有生成内容' in reply and not s.task_complete
    assert not s.memory.tool_call_log and s.messages[0]['content']=='measure'


def test_bound(monkeypatch):
    for text,expected in [('nan',60),('0',60),('bad',60),('26',26)]:
        monkeypatch.setenv('BIMEM_STREAM_IDLE_SECONDS',text)
        assert sd.idle_limit()==expected
