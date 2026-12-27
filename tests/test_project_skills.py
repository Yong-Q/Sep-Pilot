"""Exercise project discovery in the actual session and sandbox paths."""
import json
from types import SimpleNamespace

import pytest

from agents.config import AgentConfig
from agents.defns import AGENT_REGISTRY, ORCHESTRATOR, SUPERVISOR
from agents.goal_contract import GoalContract
from agents.parallel_workflow import READ_ONLY
from agents.project_skills import SKILLS, discover, event_guidance, match, session_discover
from agents.registry import get_registry
from agents.session import Session
from agents.watch_context import clear_context, set_context
from bimem_agent.catalog import skill_index
from tests.test_sandbox_recipe import finished, factory


def test_all_catalog_ids_and_native_owners_resolve():
    registry = get_registry()
    assert skill_index().keys() <= SKILLS.keys()
    index = registry.execute_dict('discover_skills', {})
    assert not index['execution_authority'] and index['read_only']
    assert set(index['skills']) == set(SKILLS)
    for key, spec in SKILLS.items():
        card = discover(registry, key)['matches'][0]
        assert card['id'] == key and len(card['sha256']) == 64
        assert set(card['tools']) == set(spec.tools)
        for name, owners in card['tools'].items():
            assert registry.get(name) and owners
            assert all(name in AGENT_REGISTRY[role].function_map() for role in owners)
    for alias, target in index['aliases'].items():
        assert match(alias)[0] == target
    assert 'discover_skills' in READ_ONLY
    assert 'run_xtb_optimize' in AGENT_REGISTRY['adsorption'].function_map()
    assert 'run_xtb_optimize' not in ORCHESTRATOR.function_map()
    assert 'discover_skills' not in SUPERVISOR.function_map()


@pytest.mark.parametrize('query, expected', [
    ('Zeo++ 计算孔径，再做 cDFT 和 GCMC', {'pore-analysis', 'cdft', 'adsorption'}),
    ('分子动力学 MD 和 String-TST', {'md-optimize', 'string-tst'}),
    ('用 Uni-MOF 复核候选，写一份带图的报告', {'membrane-design', 'nature-writing', 'nature-figure'}),
    ('主动学习', {'machine-learning'}),
    ('斜晶胞 CIF 的孔径、经典流体吸附、扩散势垒，不提交作业', {'cif', 'pore-analysis', 'cdft', 'string-tst'}),
    ('筛选结果以分面图展示', {'analysis', 'nature-figure'}),
    ('run_analysis_sandbox', {'sandbox-analysis'}),
    ('hello', set()), ('readme.md', set()), ('admin', set()),
])
def test_relevant_skill_families(query, expected):
    assert set(match(query)) == expected


def test_discovery_never_executes_or_imports_user_content(tmp_path, monkeypatch):
    registry = get_registry()
    for tool in registry.all_tools():
        if tool.name != 'discover_skills':
            monkeypatch.setattr(tool, 'execute', lambda _: pytest.fail('unexpected execution'))
    for bad in ({'path': '/tmp'}, {'query': 1}, {'query': 'A' * 1025},
                {'output_format': 'py'}, {'username': 'other'}):
        assert registry.validate_params('discover_skills', bad)
    result = registry.execute_dict('discover_skills', {'query': 'GCMC ; SECRET_MARKER /tmp/test'})
    assert result['matches'][0]['id'] == 'adsorption'
    assert 'SECRET_MARKER' not in json.dumps(result)
    assert 'qsub' not in json.dumps(result)
    assert not discover(registry, 'not-a-real-name')['matches']


def test_actual_request_gets_only_current_guidance_and_tool_definitions(tmp_path, monkeypatch):
    captured = []
    def provider(**kwargs):
        captured.append(kwargs)
        return SimpleNamespace(content=[], stop_reason='end_turn')
    monkeypatch.setattr('agents.codex_provider.call_codex_model', provider)
    session = Session(config=AgentConfig(model_provider='codex_cli', project_root=tmp_path))
    session._current_line_id = 'example'
    session.goal_contract = GoalContract.from_user_message('执行 String-TST')
    session.messages = [{'role': 'user', 'content': '执行 String-TST'}]
    session._call_api(ORCHESTRATOR)
    request = captured[-1]
    assert 'run_string_tst' in request['system'].split('[CURRENT DRAFT TOOL SCHEMAS]')[1]
    assert not any(t['name'] == 'run_string_tst' for t in request['tools'])
    assert '[PROJECT SKILLS' in json.dumps(request['messages'])
    assert '[PROJECT SKILLS' not in json.dumps(session.messages)
    session.context['scientific_review_question'] = '谢谢'
    session._call_api(ORCHESTRATOR)
    assert '[PROJECT SKILLS' not in json.dumps(captured[-1]['messages'])
    metrics = session.context['model_call_metrics']
    assert list(metrics[-2]['history_compaction']['project_skills']) == ['string-tst']
    assert 'project_skills' not in metrics[-1]['history_compaction']


def test_repair_guidance_uses_only_verified_tool_identity():
    payload = {'failed_call': {'tool': 'run_cdft', 'evidence_path': 'PRIVATE'}, 'diagnosis': 'INJECTED'}
    hint = event_guidance({'payload': payload}, get_registry())
    assert 'workflow-recovery' in hint and 'cdft' in hint
    assert 'PRIVATE' not in hint and 'INJECTED' not in hint


def test_session_owns_recipe_and_cannot_fetch_a_foreign_script(finished):
    root, state = finished
    session = SimpleNamespace(registry=get_registry(), _runtime_snapshot=lambda: state,
                              _evidence_root=root / 'evidence')
    try:
        set_context('tester', 'recipe')
        result = session_discover(session, 'sandbox', 'json')
        assert result['script_candidate']['script_path'].startswith(str(root) + '/')
        assert 'secret' not in json.dumps(result)
        set_context('someone_else', 'recipe')
        assert session_discover(session, 'sandbox', 'json')['script_candidate'] is None
    finally:
        clear_context()


def test_live_tool_ownership_and_guide_identity_change_together(monkeypatch):
    registry = get_registry()
    before = discover(registry, 'xtb')['matches'][0]
    owner = AGENT_REGISTRY['adsorption']
    monkeypatch.setattr(owner, 'functions', [f for f in owner.functions if f.__name__ != 'run_xtb_optimize'])
    after = discover(registry, 'xtb')['matches'][0]
    assert 'run_xtb_optimize' not in after['tools']
    assert before['sha256'] != after['sha256']


def test_background_failure_does_not_copy_an_unrelated_old_request(tmp_path):
    from agents.project_skills import project
    session = Session(config=AgentConfig(project_root=tmp_path))
    session.context['scientific_review_question'] = '画一张分面图'
    session._control_source = {'origin': 'system'}
    state = {'nodes': {'job': {'status': 'failed', 'contract': {'tool': 'run_cdft'}}}}
    cards, _ = project(session, ORCHESTRATOR, state)
    assert [item['id'] for item in cards] == ['workflow-recovery', 'cdft']
    session._control_source = {'origin': 'user'}
    cards, _ = project(session, ORCHESTRATOR, state)
    assert [item['id'] for item in cards] == ['nature-figure']


def test_guide_does_not_enable_cross_domain_schema_or_execution(tmp_path):
    from agents.project_skills import project
    session = Session(config=AgentConfig(project_root=tmp_path))
    session._current_line_id = 'line'
    session.goal_contract = GoalContract.from_user_message('只查看当前会话，不提交 GCMC')
    cards, definitions = project(session, ORCHESTRATOR, {})
    assert cards and not definitions
    assert 'run_gcmc_isotherm' not in ORCHESTRATOR.function_map()
    assert '膜材料 C2H4/C2H6 专项' not in ORCHESTRATOR.get_instructions()
    assert not session.goal_contract.guard_tool_call('run_gcmc_isotherm', {})[0]


def test_declined_deliverables_do_not_pollute_skill_selection():
    keys = match('把结果转换成一份 CSV，不需要图或报告。')
    assert 'sandbox-analysis' in keys and 'nature-writing' not in keys
    assert 'nature-figure' not in match('Return CSV only, without plots or reports.')
    assert 'nature-figure' in match('不要写报告，画图即可')
    assert 'nature-writing' in match('写报告，不需要图')
