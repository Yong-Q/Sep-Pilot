"""A completed graph may skip tick only after a fully idle native sweep."""
import asyncio
import json
import os
from types import SimpleNamespace

import pytest

from agents.lifecycle import LifecycleStore
from agents import workflow_idle


@pytest.fixture
def dispatcher(tmp_path, monkeypatch):
    import api
    owner = dict(username='alice', conv_id='complete')
    root = tmp_path / 'runs' / 'alice' / 'complete'
    root.mkdir(parents=True)
    store = LifecycleStore(root / 'lifecycle.json')
    store.initialize()
    graph = tmp_path / 'workflows.json'
    state = dict(**owner, status='completed', plan_version=4, goal_contract={'version': 1},
                 nodes={'step': {'status': 'succeeded', 'phase': 'finish'}},
                 outbox={'notice': {'sent': True}})
    graph.write_text(json.dumps(state))
    checkpoint = root / 'session_checkpoint.json'
    lines = tmp_path / 'lines.json'
    watch_path = tmp_path / 'watch.json'
    for path in (checkpoint, lines, watch_path):
        path.write_text('{}')
    counters = {'snapshots': 0, 'ticks': 0, 'pending': 0, 'recover_claims': 0, 'heartbeat': 0}

    def count(method):
        native = getattr(store, method)
        def call(*args):
            counters[method] += 1
            return native(*args)
        return call

    for method in ('pending', 'recover_claims', 'heartbeat'):
        monkeypatch.setattr(store, method, count(method))

    def snapshot():
        counters['snapshots'] += 1
        return json.loads(graph.read_text())

    def tick(*args):
        counters['ticks'] += 1

    goal = SimpleNamespace(execution_authorized=True, approved_plan_version=4, version=1)
    goal.to_dict = lambda: dict(version=goal.version, method=getattr(goal, 'method', 'existing'))
    session = SimpleNamespace(
        _runtime_snapshot=snapshot, _lifecycle_store=store, _interrupt_requested=lambda: False,
        _pending_user_interaction=None, _pending_param_question='', _waiting_for_user_input=False,
        _pending_handoff=None, _pending_workflow_patch=None, _awaiting_plan_approval=False,
        task_complete=True, goal_contract=goal, _current_line_id='complete')
    conv = SimpleNamespace(**owner, session=session, is_processing=False, current_uid='turn',
                           interrupt_requested=False, interrupt_message='', last_progress_at=None)
    watch = SimpleNamespace(_watch_file=watch_path, list=lambda: [])
    runtime = SimpleNamespace(**owner, lifecycle=store, root=root, main=session, futures={},
                              store=SimpleNamespace(path=graph), task_lines=SimpleNamespace(_file=lines),
                              tick=tick, job_watch=watch)
    monkeypatch.setattr(api, '_watch', watch)
    monkeypatch.setattr(api, '_ensure_workflow_runtime', lambda _: runtime)
    monkeypatch.setattr(api, '_workflow_runtimes', {('alice', 'complete'): runtime})
    async def dispatch():
        await api._dispatch_conversation_lifecycle('alice', conv, store)

    return SimpleNamespace(conv=conv, session=session, goal=goal, runtime=runtime, store=store,
                           graph=graph, state=state, root=root, lines=lines, checkpoint=checkpoint,
                           watch_path=watch_path, counters=counters, dispatch=dispatch)


def test_steady_completed_poll_skips_graph_reads_only(dispatcher, monkeypatch):
    case = dispatcher
    async def run():
        await case.dispatch()
        assert case.counters['ticks'] == 1
        await case.dispatch()
        assert case.counters == dict(snapshots=2, ticks=1, pending=2, recover_claims=2, heartbeat=2)
        monkeypatch.setattr(workflow_idle, 'FULL_SWEEP_SECONDS', 0)
        await case.dispatch()
        assert case.counters['ticks'] == 2

    asyncio.run(run())


@pytest.mark.parametrize('source', ['graph', 'lines', 'checkpoint', 'watch_path', 'recovery',
                                    'turn', 'user_control', 'active', 'pause', 'goal', 'new_event',
                                    'future', 'review', 'pending_patch', 'session', 'waiting'])
def test_change_invalidates_completed_sweep(dispatcher, source):
    case = dispatcher
    async def run():
        await case.dispatch()
        if source in {'graph', 'lines', 'checkpoint', 'watch_path'}:
            path = getattr(case, source)
            new = path.with_suffix('.new')
            new.write_bytes(path.read_bytes())
            os.utime(new, ns=(path.stat().st_mtime_ns,) * 2)
            new.replace(path)
        elif source == 'recovery':
            (case.root / 'recovery_state.json').write_text('{}')
        elif source == 'turn':
            case.conv.current_uid = 'next'
        elif source == 'user_control':
            case.conv._workflow_user_control_epoch = 3
        elif source == 'active':
            case.conv.is_processing = True
        elif source == 'pause':
            case.conv.interrupt_requested = True
        elif source == 'goal':
            case.goal.method = 'new'
        elif source == 'new_event':
            case.store.emit('notification', {}, event_id='new')
            case.store.receipt('new', 'supervisor', 'delivered')
            case.store.receipt('new', 'main_chat', 'delivered')
        elif source == 'future':
            case.runtime.futures['step'] = object()
        elif source == 'review':
            case.session._awaiting_plan_approval = True
        elif source == 'pending_patch':
            case.session._pending_workflow_patch = {'review': True}
        elif source == 'session':
            case.conv.session = SimpleNamespace(**vars(case.session))
        elif source == 'waiting':
            case.session._pending_user_interaction = {'tool': 'lifecycle_wait'}
        await case.dispatch()
        assert case.counters['ticks'] == 2

    asyncio.run(run())


@pytest.mark.parametrize('change', [
    dict(status='active'), dict(nodes={}), dict(nodes={'step': {'status': 'pending'}}),
    dict(outbox={'one': {'sent': False}}), dict(user_paused=True), dict(username='other'),
    dict(scientific_owner_reviews={'one': {'phase': 'reviewing', 'binding': {'step_id': 'step'}}}),
    dict(failure_recovery={'incidents': {'one': {'phase': 'repairing'}}}),
])
def test_only_complete_stable_graph_can_seed_cache(dispatcher, change):
    case = dispatcher
    case.state.update(change)
    case.graph.write_text(json.dumps(case.state))
    async def run():
        await case.dispatch()
        await case.dispatch()
        assert case.counters['ticks'] == 2

    asyncio.run(run())


def test_pending_or_workflow_change_during_mailbox_read_forces_full_sweep(dispatcher, monkeypatch):
    case = dispatcher
    async def run():
        await case.dispatch()
        with monkeypatch.context() as patch:
            patch.setattr(case.store, 'pending', lambda: [{'kind': 'waiting_jobs', 'supervisor': 'delivered',
                                                           'main_chat': 'delivered', 'event_id': 'job'}])
            await case.dispatch()
        await case.dispatch()
        assert case.counters['ticks'] == 3
        def change_graph():
            case.state['status'] = 'active'
            case.graph.write_text(json.dumps(case.state))
            return []
        monkeypatch.setattr(case.store, 'pending', change_graph)
        await case.dispatch()
        assert case.counters['ticks'] == 4
    asyncio.run(run())


@pytest.mark.parametrize('job', [None, {'terminal': False, 'state': 'RUNNING'},
                                  {'terminal': True, 'state': 'UNCONFIRMED'},
                                  {'terminal': True, 'state': 'FAILED', 'failed': True},
                                  {'terminal': True, 'state': 'COMPLETED', 'pending_notification': {'id': '42'}}])
def test_missing_or_unsettled_job_never_skips_dispatch(dispatcher, job):
    case = dispatcher
    case.state['nodes']['step']['job_ids'] = ['42']
    case.graph.write_text(json.dumps(case.state))
    if job:
        case.runtime.job_watch.list = lambda: [dict(job, job_id='42', username='alice', conv_id='complete')]

    async def run():
        await case.dispatch()
        await case.dispatch()
        assert case.counters['ticks'] == 2

    asyncio.run(run())


def test_invalidated_during_first_tick_cannot_seed_a_negative_hit(dispatcher):
    case = dispatcher
    native = case.runtime.tick

    def tick(*args):
        native(*args)
        case.runtime.tick = native
        case.checkpoint.write_text('{"revision": 2}')

    case.runtime.tick = tick
    async def run():
        await case.dispatch()
        await case.dispatch()
        await case.dispatch()
        assert case.counters['ticks'] == 2

    asyncio.run(run())
