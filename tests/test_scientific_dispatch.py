"""Exercise live local scientific tools and bounded DAG scheduling, without Slurm."""
import json
from pathlib import Path

import pytest

from agents.workflow_priority import order_dispatch
from tests.test_parallel_workflow import factory, node
from tests.test_charge_contract import CIF


def test_ready_wave_skips_conflicts_and_uses_one_transaction(factory, monkeypatch):
    import agents.parallel_workflow as pw
    rt = factory([node('a', locks=['global:shared']), node('b', locks=['global:shared']),
                  node('c'), node('join', deps=['a', 'c'])])
    rt.start(1)
    store = rt.store
    revision = store.dispatch_revision(rt.snapshot())
    calls = []
    original = pw.json_transaction
    monkeypatch.setattr(pw, 'json_transaction', lambda path: calls.append(path) or original(path))
    claims = store.claim_ready(rt.workflow_id, ['a', 'b', 'join', 'c'], revision, 4)
    assert calls == [store.path]
    assert [key for key, _ in claims] == ['a', 'c']
    assert len(store.snapshot()['leases']) == 2


def test_ready_wave_respects_stop_and_stale_plan(factory):
    rt = factory([node('a'), node('b')])
    rt.start(1)
    store = rt.store
    revision = store.dispatch_revision(rt.snapshot())
    def claim(**kwargs):
        return store.claim_ready(rt.workflow_id, ['a', 'b'], revision, 2, **kwargs)
    assert not claim(control_valid=lambda: False)
    store.user_pause(rt.workflow_id, True)
    store.user_pause(rt.workflow_id, False)
    assert not claim()
    assert not store.snapshot().get('leases')


def test_blocked_descendants_do_not_inflate_priority():
    specs = [node('side'), node('seed'), node('extra'), node('bad', deps=['side']),
             node('bad2', deps=['side']), node('charge', deps=['seed'])]
    state = {'nodes': {n['step_id']: {'contract': n, 'status': 'pending'} for n in specs}}
    assert order_dispatch(state, ['side', 'seed', 'extra'], {'bad', 'bad2'}) == ['seed', 'side', 'extra']


def test_pool_failure_after_enqueue_cannot_start_released_job(factory, monkeypatch):
    rt = factory([node('a'), node('b'), node('c')])
    rt.start(1)
    queued = []
    calls = []
    monkeypatch.setattr(rt, '_worker', lambda key, ticket: calls.append(key))
    def reject(*args):
        queued.append(args)
        raise RuntimeError('thread unavailable')
    monkeypatch.setattr(rt.pool, 'submit', reject)
    with pytest.raises(RuntimeError, match='thread unavailable'):
        rt.tick()
    callback, *args = queued[0]
    callback(*args)
    assert not calls and not rt.store.snapshot()['leases']
    assert all(n['status'] == 'pending' for n in rt.snapshot()['nodes'].values())


def test_local_scientific_wave_and_join(factory, tmp_path):
    source = tmp_path / 'charged.cif'
    source.write_text(CIF)
    cases = [('pressure', 'MPa', 'bar', 0.1, 1), ('temperature', 'C', 'K', 25, 298.15),
             ('energy', 'kcal/mol', 'kJ/mol', 1, 4.184), ('time', 'ns', 'ps', 1, 1000),
             ('length', 'nm', 'angstrom', 1, 10)]
    specs = [node(q, tool='convert_physical_units', args=dict(quantity=q, from_unit=a, to_unit=b, value=v))
             for q, a, b, v, _ in cases]
    specs += [node('charge', tool='validate_framework_charges', args=dict(cif_path=str(source),
              expected_net_charge=0, charge_source='fixture')),
              node('checked', str(source), deps=['charge'])]
    specs.append(node('join', str(source), deps=[n['step_id'] for n in specs]))
    rt = factory(specs)
    rt.start(1)
    rt.max_workers = 2
    for wave in range(8):
        rt.tick()
        if not wave:
            assert set(rt.futures) == {'charge', 'pressure'}
        for future in rt.futures.values():
            future.result(timeout=10)
        state = rt.snapshot()
        if state['status'] != 'active':
            break
    assert state['status'] == 'completed', {k:n.get('error') for k,n in state['nodes'].items()}
    for q, _, _, _, expected in cases:
        assert state['nodes'][q]['result']['value'] == pytest.approx(expected)
    saved = json.loads(Path(state["nodes"]["join"]["checkpoint_path"]).read_text())
    assert set(saved['context']['dependency_results']) == set(state['nodes']) - {'join'}
    assert not rt.store.snapshot()['leases']
