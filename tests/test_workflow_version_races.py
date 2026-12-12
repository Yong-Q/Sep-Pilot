"""Store transactions racing a newer plan must preserve the newer decision."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from agents.parallel_workflow import WorkflowStore


def plan(revision, goal_version=None):
    node = {'step_id': 'inspect', 'tool': 'read_file', 'agent': 'analyst',
            'arguments': {'path': f'file-{revision}.csv'}, 'depends_on': [],
            'resources': [], 'expected_outputs': []}
    return [node], {'version': goal_version or revision,
                    'approved_plan_version': revision, 'approved_nodes': [node]}


@pytest.mark.parametrize('stale_plan,stale_goal', [(1, 1), (2, 1), (3, 1)])
def test_late_activation_cannot_rollback_plan_or_goal(tmp_path, stale_plan, stale_goal):
    store = WorkflowStore(tmp_path / 'workflow.json')
    wid = store.identity('scientist', 'session')
    store.activate(wid, *plan(1), 'scientist', 'session')
    proceed = Event()
    def delayed_activation():
        assert proceed.wait(timeout=3)
        nodes, goal = plan(stale_plan, stale_goal)
        return store.activate(wid, nodes, goal, 'scientist', 'session')
    with ThreadPoolExecutor(max_workers=1) as executor:
        delayed = executor.submit(delayed_activation)
        store.activate(wid, *plan(2), 'scientist', 'session')
        before = store.path.read_bytes()
        proceed.set()
        with pytest.raises(ValueError, match='stale'):
            delayed.result(timeout=3)
    assert store.path.read_bytes() == before


def test_scheduled_tick_cannot_claim_replacement_node(tmp_path):
    store = WorkflowStore(tmp_path / 'workflow.json')
    wid = store.identity('scientist', 'session')
    store.activate(wid, *plan(1), 'scientist', 'session')
    observed = store.snapshot(wid)
    store.activate(wid, *plan(2), 'scientist', 'session')
    before = store.path.read_bytes()
    assert store.claim(wid, 'inspect', expected_versions=store.dispatch_revision(observed)) is None
    assert store.path.read_bytes() == before
    revision = store.dispatch_revision(store.snapshot(wid))
    store.user_pause(wid)
    store.user_pause(wid, False)
    assert store.claim(wid, 'inspect', expected_versions=revision) is None
    refreshed = store.dispatch_revision(store.snapshot(wid))
    assert store.claim(wid, 'inspect', expected_versions=refreshed)['status'] == 'running'
