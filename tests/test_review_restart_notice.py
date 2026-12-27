"""A dead last reviewer must yield to the supervisor without granting acceptance."""
import copy

import pytest

from agents.lifecycle import superseded_runtime_event
from agents.state_io import json_transaction
from agents.workflow_review_stage import WorkflowReviewStage, _process
from tests.test_readonly_orphan_recovery import factory, DEAD_PID, node


def interrupted(factory, legacy):
    rt = factory([node("review")])
    rt.start(1)
    ticket = rt.store.claim(rt.workflow_id, 'review')
    controller = WorkflowReviewStage(rt)
    with json_transaction(rt.store.path) as data:
        state = data['workflows'][rt.workflow_id]
        current = state['nodes']['review']
        current.update(status='prefinish', tool_returned=True, jobs_confirmed_terminal=True,
                       job_ids=['123'], token=ticket['token'])
    # Use a controlled fake reviewer for the read_file fixture.
    controller._authority = lambda state, step: not state.get('user_paused')
    event = controller.observe('review')
    with json_transaction(rt.store.path) as data:
        state = data['workflows'][rt.workflow_id]
        record = next(iter(state['scientific_owner_reviews'].values()))
        record.update(rounds=2, phase='reviewing', lease={'process': dict(_process(), pid=DEAD_PID)})
        if legacy:
            record.pop('lease')
            record.update(phase='blocked', history=[{'transition': 'dead_owner_recovered'}])
    return controller, event['event_id'] + ':blocked'


@pytest.mark.parametrize('legacy', (True, False))
def test_dead_last_review_releases_one_notice_only(factory, legacy):
    stage, key = interrupted(factory, legacy)
    before = stage.runtime.snapshot()
    assert stage.recover()
    after = stage.runtime.snapshot()
    assert after['nodes'] == before['nodes']
    assert after['nodes']['review']['status'] == 'prefinish'
    event = after['outbox'][key]
    assert event['kind'] == 'worker_scientific_review_blocked'
    assert not event['payload']['scientific_acceptance']
    assert event['payload']['not_resubmitted']
    assert not superseded_runtime_event(event, after)
    assert not stage.recover(observed_state=before)
    assert not stage.recover()
    assert stage.runtime.snapshot() == after
    for patch in [{'status': 'succeeded'}, {'token': 'other'}]:
        changed = copy.deepcopy(after)
        changed['nodes']['review'].update(patch)
        assert superseded_runtime_event(event, changed)
    assert superseded_runtime_event(event, dict(after, plan_version=7))


@pytest.mark.parametrize('change', ('pause', 'other_token', 'result_changed'))
def test_stale_blocked_review_does_not_wake_main(factory, change):
    stage, key = interrupted(factory, True)
    before = stage.runtime.snapshot()
    with json_transaction(stage.runtime.store.path) as data:
        state = data['workflows'][stage.runtime.workflow_id]
        if change == 'pause':
            state['user_paused'] = True
        elif change == 'other_token':
            state['nodes']['review']['token'] = 'other'
        else:
            state['nodes']['review']['result'] = {'changed': True}
    assert not stage.recover(observed_state=before)
    assert key not in stage.runtime.snapshot()['outbox']
