"""A sandbox failure should reach repair planning without rerunning user code."""
from pathlib import Path
from types import SimpleNamespace

from agents import plot_sandbox, registry
from agents.failure_recovery import diagnostic_revision


def _inspect(monkeypatch, tmp_path):
    root = Path(registry.__file__).resolve().parents[1]
    monkeypatch.setattr(registry, 'get_config', lambda: SimpleNamespace(project_root=root))
    target = tmp_path / 'unexpected'
    result = registry.get_registry().execute_dict('inspect_runtime', {
        'tool_name': 'run_analysis_sandbox',
        'arguments': {'script': f"open({str(target)!r}, 'w').close()"},
    })
    assert not target.exists()
    return result


def test_sandbox_failure_routes_to_readonly_source_inspection(monkeypatch, tmp_path):
    result = _inspect(monkeypatch, tmp_path)
    assert result['ok'] and result['read_only']
    assert result['kind'] == 'internal_python_source_identity'
    assert not result['execution_authorized']
    assert not result['scientific_acceptance']
    assert not result['external_dependencies_verified']
    assert not result['provider_connectivity_verified']
    assert {check['name'] for check in result['checks']} == {
        'agents.registry._exec_run_analysis_sandbox',
        'agents.plot_sandbox.plot_result_code',
        'agents.plot_sandbox_worker.native_data_output_contract',
    }


def test_changed_loaded_sandbox_invalidates_only_its_diagnosis(monkeypatch, tmp_path):
    before = diagnostic_revision('run_analysis_sandbox')
    unrelated = diagnostic_revision('run_pore_analysis')

    def stale_executor(**kwargs):
        raise AssertionError('inspection must never call the executor')

    monkeypatch.setattr(plot_sandbox, 'plot_result_code', stale_executor)
    assert diagnostic_revision('run_analysis_sandbox') != before
    assert diagnostic_revision('run_pore_analysis') == unrelated
    result = _inspect(monkeypatch, tmp_path)
    assert not result['ok']
    assert result['error'] == 'loaded internal capability differs from current source'
    assert not result['execution_authorized']


def test_native_failure_is_handed_to_repair_planner(tmp_path, monkeypatch):
    """Replay an owned failed sandbox call through the real diagnostic registry."""
    import json
    from agents.config import AgentConfig
    from agents.failure_recovery import FailureRecovery
    from agents.goal_contract import GoalContract
    from agents.session import Session
    from agents.state_io import compact_checkpoint_evidence, write_checkpoint, apply_evidence_references

    owner = {'username': 'tester', 'conv_id': 'repair'}
    root = tmp_path / 'tester' / 'repair'
    evidence = root / 'evidence'
    evidence.mkdir(parents=True)
    config = AgentConfig(api_key='test', project_root=Path(registry.__file__).resolve().parents[1])
    monkeypatch.setattr(registry, 'get_config', lambda: config)
    actor = Session(config=config, registry=registry._build_default_registry())
    actor._evidence_root = evidence
    actor._current_line_id = 'repair'
    step = 'analyze'
    args = {'script': "raise ModuleNotFoundError('fixture')"}
    contract = {'step_id': step, 'agent': 'analyst', 'tool': 'run_analysis_sandbox', 'arguments': args,
                'expected_outputs': [], 'depends_on': []}
    goal = GoalContract.from_user_message('Analyze the supplied measurements.')
    goal.execution_authorized = True
    goal.approved_plan_version = 1
    goal.approved_nodes = [contract]
    actor.goal_contract = goal

    # Use the same compaction and evidence writer as a native session.
    def checkpoint_for(target, checkpoint_owner):
        def save(state, reason):
            state['owner'] = checkpoint_owner
            refs = compact_checkpoint_evidence(state, evidence)
            write_checkpoint(target, state)
            apply_evidence_references(actor.memory, refs)
        return save

    actor._persist_chain = lambda *args: None
    producer_path = root / 'producer.json'
    actor._on_checkpoint = checkpoint_for(producer_path, {**owner, 'step_id': step})
    result = {'error': 'sandbox import failed', 'executed': True}
    actor.memory.record_tool_call('analyst', contract['tool'], args, json.dumps(result), failed=True)
    actor._checkpoint('synthetic_worker_failed')
    call = actor.memory.tool_call_log[-1]
    failed = {'contract':contract, 'result':result, 'status':'failed', 'token':'a' * 32,
              'started_at':call['time'] - 1, 'tool_returned':True, 'dispatch_phase':'entered_tool',
              'result_ref': {'call_id':call['call_id'], 'evidence_path':str(evidence / (call['call_id'] + '.json')),
                             'checkpoint_path':str(producer_path)}}
    state = {**owner, 'status':'needs_user', 'plan_version':1,
             'goal_contract':goal.to_dict(), 'nodes':{step:failed}}
    path = root / 'workflow.json'
    write_checkpoint(path, {'workflows': {'w':state}})
    runtime = SimpleNamespace(**owner, root=root, workflow_id='w', main=actor,
                              store=SimpleNamespace(path=path), futures={}, job_watch=None,
                              snapshot=lambda:json.loads(path.read_text())['workflows']['w'],
                              flush_events=lambda:None)
    machine = FailureRecovery(runtime)
    observed = machine.observe(step)
    assert observed
    inspector_path = root / 'diagnostic.json'
    actor._on_checkpoint = checkpoint_for(inspector_path, {**owner, 'role':'diagnostician'})
    diagnosis = machine.run_diagnosis(actor, observed['incident_id'], observed['revision'],
                                      checkpoint_path=inspector_path)
    assert diagnosis['phase'] == 'repair_required'
    assert diagnosis['retry_granted'] is False
    final_state = runtime.snapshot()
    event = final_state['outbox'][diagnosis['event_id']]
    assert event['payload']['failure_recovery']['role'] == 'repair_planner'
    assert final_state['nodes'][step] == failed
    assert final_state['goal_contract'] == state['goal_contract']
