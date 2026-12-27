"""Discovery misses and legacy delegation must not derail scientific planning."""
import json
from types import SimpleNamespace

from anthropic.types import ToolUseBlock, TextBlock
from agents.config import AgentConfig
from agents.defns import ORCHESTRATOR
from agents.registry import _build_default_registry
from agents.session import Session
from agents.task_line import TaskLineStore


def test_miss_suggests_current_tools_without_scheduling_an_incident(tmp_path):
    registry = _build_default_registry()
    session = Session(config=AgentConfig(api_key='test', project_root=tmp_path), registry=registry)
    result = registry.execute_dict('get_tool_schema', {'tool_name': 'ml_membrane_archive_screen'})
    assert result['executed'] is False and result['ok'] is False
    suggestions = result['related_capabilities']
    assert 1 <= len(suggestions) <= 4
    assert 'ml_membrane_design' in {item['name'] for item in suggestions}
    assert all(registry.get(item['name']) for item in suggestions)
    calls = [{'type': 'tool_use', 'id': 'lookup', 'name': 'get_tool_schema'}]
    def failures(payload):
        return session._detect_tool_failures([{'tool_use_id': 'lookup', 'content': json.dumps(payload)}], calls)
    assert not failures(result)
    assert failures(dict(result, isError=True))
    assert failures({'error': 'registry unavailable'})
    calls[0]['name'] = 'inspect_runtime'
    assert failures(result)


def test_dag_orchestrator_can_still_inspect_after_four_calls(tmp_path, monkeypatch):
    store = TaskLineStore(str(tmp_path / 'lines.json'))
    store.begin_line('case')
    monkeypatch.setattr('agents.task_line.get_store', lambda: store)
    registry = _build_default_registry()
    session = Session(config=AgentConfig(api_key='test', project_root=tmp_path), registry=registry)
    session._current_line_id = 'case'
    session._on_workflow_start = lambda *args: None
    session._runtime_snapshot = lambda: {}
    session.messages = [{'role': 'user', 'content': 'Inspect the input without submitting a job.'}]
    for i in range(4):
        session.memory.record_tool_call('lead-orchestrator', 'task_line_query', {'i': i}, '{}')
    responses = iter([
        SimpleNamespace(content=[ToolUseBlock(type='tool_use', id='lookup', name='grep_search',
                                            input={'pattern': 'example', 'path': '.'})]),
        SimpleNamespace(content=[TextBlock(type='text', text='Done.')]),
    ])
    session._call_api = lambda agent: next(responses)
    monkeypatch.setattr('agents.defns._registry', registry)
    called = []
    monkeypatch.setattr(registry.get('grep_search'), 'execute', lambda p: called.append(p) or {'matches': []})
    session._execute_loop(ORCHESTRATOR)
    assert len(called) == 1
    assert session._chain_required_block('handoff_to_adsorption')
    assert session._chain_required_block('ml_membrane_design')

