from agents.lifecycle import superseded_runtime_event


def test_old_attempt_event_cannot_reenter_current_workflow():
    runtime = {'nodes': {'generate': {'token': 'current', 'attempt_id': 'new-attempt',
                                     'recovery_key': 'same-task', 'status': 'failed'}}}
    assert superseded_runtime_event({'kind': 'worker_uncertain', 'payload': {
        'step_id': 'generate', 'correlation_token': 'old'}}, runtime)
    assert superseded_runtime_event({'kind': 'job_failed', 'payload': {'job': {
        'recovery_key': 'same-task', 'attempt_id': 'old-attempt'}}}, runtime)
    assert not superseded_runtime_event({'kind': 'worker_failed', 'payload': {
        'step_id': 'generate', 'correlation_token': 'current'}}, runtime)


def test_legacy_runtime_event_uses_native_event_id_attempt_token():
    runtime = {'nodes': {'generate': {'token': 'b' * 32, 'status': 'failed'}}}
    assert superseded_runtime_event({'event_id': 'runtime:workflow:' + 'a' * 32 + ':failed',
        'kind': 'worker_failed', 'payload': {'step_id': 'generate', 'runtime_id': 'workflow'}}, runtime)


def test_completed_state_supersedes_old_phase_of_same_attempt():
    runtime = {'nodes': {'generate': {'token': 'current', 'status': 'succeeded'}}}
    assert superseded_runtime_event({'kind': 'worker_failed', 'payload': {
        'step_id': 'generate', 'correlation_token': 'current'}}, runtime)
    assert not superseded_runtime_event({'kind': 'worker_completed', 'payload': {
        'step_id': 'generate', 'correlation_token': 'current'}}, runtime)
    assert not superseded_runtime_event({'kind': 'user_paused', 'payload': {}}, runtime)
    assert not superseded_runtime_event({'kind': 'worker_failed', 'payload': {'step_id': 'unknown'}}, runtime)


def test_removed_attempt_requires_exact_historical_proof():
    payload = dict(step_id='old_plot', plan_version=1, correlation_token='prior')
    event = dict(kind='worker_failed', payload=payload)
    archived = dict(plan_version=1, nodes={'old_plot': {'token': 'prior'}})
    current = dict(plan_version=2, nodes={'new_plot': {'status': 'running'}}, plan_history=[archived])
    assert superseded_runtime_event(event, current)
    assert not superseded_runtime_event(event, dict(current, plan_history=[]))
    assert not superseded_runtime_event(event, dict(current, plan_version=1))
    assert not superseded_runtime_event(dict(event, kind='worker_user_message'), current)
    assert not superseded_runtime_event(dict(event, payload=dict(payload, correlation_token='other')), current)
    assert not superseded_runtime_event(event, dict(current, nodes=archived['nodes']))
