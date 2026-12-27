"""Combined coordinator operations preserve the separate planning gates."""
import pytest

from agents.config import AgentConfig
from agents.defns import ORCHESTRATOR
from agents.goal_contract import GoalContract
from agents.membrane import UNIMOF
from agents.project_skills import project
from agents.session import Session
from agents.task_line import TaskLineStore
from agents.watch_context import clear_context, set_context
from tests.test_requested_parameter_patch import sample


@pytest.fixture
def plan(tmp_path, monkeypatch):
    store = TaskLineStore(str(tmp_path / 'lines.json'))
    store.begin_line('c', username='u', conv_id='c')
    monkeypatch.setattr('agents.task_line.get_store', lambda: store)
    session = Session(config=AgentConfig(api_key='test', project_root=tmp_path))
    session.current_agent = ORCHESTRATOR
    session._current_line_id = 'c'
    question = '直接执行 Uni-MOF 乙烯乙烷吸附预测，298 K'
    session.goal_contract = GoalContract.from_user_message(question)
    events = []
    session._on_checkpoint = lambda state, reason: events.append(reason)

    def start(version, *, control_valid):
        assert control_valid()
        events.append(('dispatch', version))
        return {'scheduled': True}

    session._on_workflow_start = start
    set_context(username='u', conv_id='c')
    try:
        session._set_control_source(question)
        yield session, store, events
    finally:
        clear_context()


def initial(tmp_path):
    node = dict(step_id='score', description='predict', agent='analyst', tool=UNIMOF,
                arguments=dict(input_path=str(tmp_path / 'sample.cif')), depends_on=[])
    return dict(base_version=0, reason='Use real model',
                initial_draft=dict(nodes=[node], completion_criteria='Return prediction and model scope'))


def test_initial_proposal_persists_draft_before_compilation(plan, tmp_path):
    s, store, events = plan
    args = initial(tmp_path)
    assert not s.registry.validate_params('propose_workflow_patch', args)
    assert s.registry.validate_params('propose_workflow_patch', dict(args, draft_version=1))
    assert s.registry.validate_params('propose_workflow_patch', dict(args, continuation='apply_requested_edit'))
    assert s._plan_from_model(**args)['applied']
    assert events.index('workflow_draft_saved') < events.index('approved_workflow_before_activation') < events.index(('dispatch', 1))
    assert store.get_line('c')['plan_version'] == 1
    with pytest.raises(ValueError):
        s._plan_from_model(**args)
    assert events.count(('dispatch', 1)) == 1


@pytest.mark.parametrize('problem', ['missing', 'interrupt', 'background', 'storage', 'no_execution_authority'])
def test_initial_still_requires_durable_complete_authorized_draft(plan, tmp_path, problem):
    s, store, events = plan
    args = initial(tmp_path)
    if problem == 'missing':
        args['initial_draft']['nodes'][0]['missing_parameters'] = ['choice']
    elif problem == 'interrupt':
        s._on_interrupt_requested = lambda: 'workflow_draft_saved' in events
    elif problem == 'background':
        s._control_source['origin'] = 'system'
    elif problem == 'storage':
        s._on_checkpoint = lambda *a: (_ for _ in ()).throw(OSError('cannot persist'))
    else:
        s.goal_contract.execution_authorized = False
    if problem == 'no_execution_authority':
        assert not s._plan_from_model(**args).get('applied')
    else:
        with pytest.raises((ValueError, OSError)):
            s._plan_from_model(**args)
    assert not store.get_line('c').get('plan_version')
    assert not any(isinstance(event, tuple) for event in events)


@pytest.mark.parametrize('problem', ['none', 'new_turn', 'other_change', 'started'])
def test_combined_parameter_edit_checks_the_exact_pending_version(plan, tmp_path, problem):
    s, store, events = plan
    before, changes, goal = sample()
    before['depends_on'] = changes[0]['node']['depends_on'] = []
    before['arguments']['cif_dir'] = changes[0]['node']['arguments']['cif_dir'] = str(tmp_path / 'cifs')
    (tmp_path / 'cifs').mkdir()
    store.apply_workflow_patch('c', [dict(operation='upsert', step_id='validate', node=before)],
                               0, 1, 'original approved plan', tmp_path)
    s.goal_contract = goal
    goal.approved_plan_version = 1
    goal.approved_nodes = [before]
    s._set_control_source('GCMC按1000 cycles测试，继续执行')
    if problem == 'new_turn':
        def checkpoint(state, reason):
            if reason == 'requested_edit_before_application':
                s._set_control_source('先停下')
        s._on_checkpoint = checkpoint
    elif problem == 'other_change':
        changes[0]['node']['arguments']['cycles'] = 500
    elif problem == 'started':
        s._runtime_snapshot = lambda: {'nodes': {'validate': {'status': 'running'}}}
    args = dict(base_version=1, reason='Apply user cycle budget', changes=changes,
                continuation='apply_requested_edit')
    assert not s.registry.validate_params('propose_workflow_patch', args)
    if problem in ('started', 'new_turn'):
        with pytest.raises(ValueError, match='superseded|unexecuted|already started|owns running/unknown resources'):
            s._plan_from_model(**args)
    else:
        assert bool(s._plan_from_model(**args).get('applied')) == (problem == 'none')
    assert store.get_line('c')['plan_version'] == (2 if problem == 'none' else 1)
    assert events.count(('dispatch', 2)) == int(problem == 'none')
    if problem == 'none':
        assert s.context['approved_execution_proof']['control_source'] == s._control_source
        assert 'requested_edit_before_application' in events


def test_multi_skill_plan_includes_output_schema_without_a_lookup(plan):
    s, _, _ = plan
    s.goal_contract = GoalContract.from_user_message('执行 COF 逆向设计档案筛选，导出 CSV')
    _, definitions = project(s, ORCHESTRATOR, {})
    names = [d['name'] for d in definitions]
    assert 'run_analysis_sandbox' in names
    assert 'analyze_gcmc_screening' not in names
    assert 'run_analysis_sandbox' not in ORCHESTRATOR.function_map()
