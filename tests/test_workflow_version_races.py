"""Store transactions racing a newer plan must preserve the newer decision."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event, current_thread, main_thread

import pytest

from agents.parallel_workflow import WorkflowStore
from tests.test_parallel_workflow import factory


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


def test_idle_recovery_scan_does_not_open_taskline(factory, monkeypatch):
    """A normal, pending graph has no pre-dispatch projection to reconcile."""
    from tests.test_parallel_workflow import node
    rt = factory([node('read')])
    rt.start(1)
    calls = []
    original = rt._line
    def counted():
        if current_thread() is main_thread():
            calls.append(1)
        return original()
    monkeypatch.setattr(rt, '_line', counted)
    rt.recover_notifications(rt.snapshot())
    assert calls == []


def test_superseding_a_plan_uses_the_active_conversation_owner(tmp_path, monkeypatch):
    from agents import watch_context
    from agents.task_line import TaskLineStore

    lines = TaskLineStore(str(tmp_path / 'lines.json'))
    for user in ('alice', 'bob'):
        lines.begin_line('same-name', username=user, conv_id='run')
        lines.upsert_step('same-name', 'v1', username=user, conv_id='run',
                          status='pending', plan_version=1)

    monkeypatch.setattr(watch_context, 'get_context', lambda: {'username': 'bob', 'conv_id': 'run'})
    lines.supersede_plan_versions('same-name', 2)
    assert lines.get_line('same-name', username='alice', conv_id='run')['steps'][0]['status'] == 'pending'
    assert lines.get_line('same-name', username='bob', conv_id='run')['steps'][0]['status'] == 'superseded'
