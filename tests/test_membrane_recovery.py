"""Bind Slurm worker errors to the current, owned C2 request and planning stage."""
import hashlib
import json
import time
from types import SimpleNamespace

import pytest

from agents.failure_recovery import FailureRecovery, _membrane_failure
from agents.membrane import UNIMOF
from agents.report_recovery import _OwnedFiles
from agents.state_io import json_transaction


@pytest.fixture
def failed_worker(tmp_path):
    owner = dict(username='owner', conv_id='case')
    root = tmp_path / 'owner' / 'case'
    work = root / 'prediction'
    work.mkdir(parents=True)
    spec = dict(tool=UNIMOF, adapter='unimof', owner=owner, attempt_id='native-attempt')
    request = work / 'membrane_request.json'
    request.write_text(json.dumps(spec))
    digest = hashlib.sha256(request.read_bytes()).hexdigest()
    failure = work / 'membrane_failure.json'
    failure.write_text(json.dumps(dict(job_id='321', request_sha256=digest,
                                       exception='ValueError', reason='invalid CIF' * 200)))
    contract = dict(tool=UNIMOF, step_id='predict', agent='analyst', arguments={'output_dir': 'prediction'})
    receipt = dict(submitted=True, job_id='321', request_sha256=digest, work_dir=str(work))
    node = dict(contract=contract, result=receipt, job_ids=['321'], attempt_id='native-attempt',
                recovery_key='key', status='failed', token='a' * 32, tool_returned=True,
                started_at=time.time() - 2, dispatch_phase='entered_tool')
    job = dict(**owner, tool=UNIMOF, attempt_id='native-attempt', recovery_key='key',
               job_id='321', terminal=True, failed=True, state='FAILED', work_dir=str(work))
    return SimpleNamespace(owner=owner, node=node, root=root, watch={'321': job}, job=job,
                           request=request, failure=failure)


@pytest.mark.parametrize('field,value', [
    ('username', 'other'), ('conv_id', 'other'), ('attempt_id', 'old'), ('recovery_key', 'old'),
    ('tool', 'other'), ('job_id', '322'), ('state', 'UNKNOWN'), ('state', 'CANCELLED'),
    ('work_dir', '/other'), ('terminal', False), ('failed', False),
])
def test_mismatched_watcher_never_supplies_advice(failed_worker, field, value):
    case = failed_worker
    case.job[field] = value
    files = _OwnedFiles(case.root, case.owner)
    try:
        assert _membrane_failure(files, case.node, case.owner, case.watch) is None
    finally:
        files.close()


@pytest.mark.parametrize('change', ['missing', 'link', 'other_job', 'other_request', 'owner', 'attempt_id'])
def test_stale_worker_advisory_ignored(failed_worker, change):
    case = failed_worker
    if change in {'missing', 'link'}:
        moved = case.failure.rename(case.root / 'old.json')
        if change == 'link':
            case.failure.symlink_to(moved)
    else:
        failure = json.loads(case.failure.read_text())
        if change == 'other_job':
            failure['job_id'] = '322'
        elif change == 'other_request':
            failure['request_sha256'] = 'a' * 64
        else:
            spec = json.loads(case.request.read_text())
            spec[change] = 'old'
            case.request.write_text(json.dumps(spec))
            digest = hashlib.sha256(case.request.read_bytes()).hexdigest()
            case.node['result']['request_sha256'] = failure['request_sha256'] = digest
        case.failure.write_text(json.dumps(failure))
    files = _OwnedFiles(case.root, case.owner)
    try:
        assert _membrane_failure(files, case.node, case.owner, case.watch) is None
    finally:
        files.close()


def test_planner_receives_bounded_owned_worker_diagnostic(failed_worker):
    case = failed_worker
    node = case.node
    contract = node['contract']
    evidence = case.root / 'evidence'
    evidence.mkdir()
    call_path = evidence / 'submit.json'
    checkpoint = case.root / 'producer.json'
    call = dict(call_id='submit', agent='analyst', time=time.time(), failed=False, tool=UNIMOF,
                params=contract['arguments'], result=json.dumps(node['result']))
    call_path.write_text(json.dumps(call))
    record = dict(**call, evidence_path=str(call_path), result_preview=call['result'][:500])
    checkpoint.write_text(json.dumps(dict(owner=dict(**case.owner, step_id='predict'),
                                          checkpoint_at=time.time(), memory=dict(tool_call_log=[record]))))
    node['result_ref'] = dict(call_id='submit', evidence_path=str(call_path), checkpoint_path=str(checkpoint))
    goal = dict(execution_authorized=True, version=1, approved_plan_version=1, approved_nodes=[contract])
    state = dict(**case.owner, status='needs_user', plan_version=1, goal_contract=goal, nodes={'predict': node})
    path = case.root / 'workflow.json'
    path.write_text(json.dumps({'workflows': {'w': state}}))
    config = SimpleNamespace(project_root=case.root)
    runtime = SimpleNamespace(**case.owner, root=case.root, job_watch=case.watch, workflow_id='w',
        store=SimpleNamespace(path=path), futures={}, flush_events=lambda: None,
        main=SimpleNamespace(goal_contract=SimpleNamespace(to_dict=lambda: goal), _current_line_id='w', config=config),
        snapshot=lambda: json.loads(path.read_text())['workflows']['w'])
    machine = FailureRecovery(runtime)
    observed = machine.observe('predict')
    key = observed['incident_id']
    with json_transaction(path) as data:
        state = data['workflows']['w']
        incident = state['failure_recovery']['incidents'][key]
        incident.update(phase='repair_required', revision=3)
        machine._stage_event(state, incident, 'repair', 'repair_planner')
    actor = SimpleNamespace(_evidence_root=evidence, config=config, memory=SimpleNamespace(tool_call_log=[]),
                            _on_checkpoint=lambda: None, _checkpoint=lambda reason: None)
    seen = []
    result = machine.run_repair(actor, key, 3, checkpoint_path=case.root / 'repair.json', stage_runner=seen.append)
    advisory = seen[0]['payload']['failed_call']['membrane_failure']
    assert advisory['exception'] == 'ValueError'
    assert advisory['reason'] == ('invalid CIF' * 200)[:1200]
    assert advisory['sha256'] == hashlib.sha256(case.failure.read_bytes()).hexdigest()
    assert advisory['retry_granted'] is result['retry_granted'] is False
    assert runtime.snapshot()['nodes']['predict'] == node
