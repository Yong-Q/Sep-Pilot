import hashlib

import pytest

from agents.paired_metrics import compare
from tests.test_parallel_workflow import factory, node


def table(root):
    path = root / 'uptake.csv'
    path.write_text('id,gas,pred,ref\nA,X,3,1\nA,Y,0,1\nB,X,NA,2\nB,Y,0,0\nB,Z,,1\n')
    return dict(data_csv=str(path), keys=['id', 'gas'], prediction='pred', reference='ref',
                prediction_unit='mol/L', reference_unit='mol/L', group_by='gas')


def test_native_comparison_in_worker(factory, tmp_path, monkeypatch):
    root = tmp_path / 'runs/tester/c1'
    rt = factory([node('metrics', tool='compare_paired_metrics', args=dict(
        data_csv=str(root/'uptake.csv'), keys=['id', 'gas'], prediction='pred', reference='ref',
        prediction_unit='mol/L', reference_unit='mol/L', group_by='gas'))])
    table(root)
    monkeypatch.setattr('agents.workspace.get_config', lambda: rt.main.config)
    rt.start(1)
    rt.tick()
    rt.futures['metrics'].result(timeout=10)
    state = rt.snapshot()['nodes']['metrics']
    assert state['status'] == 'succeeded', state.get('error')
    result = state['result']
    assert result['source']['sha256'] == hashlib.sha256((root/'uptake.csv').read_bytes()).hexdigest()
    overall = result['overall']
    assert overall['paired'] == 3 and overall['missing'] == 2
    assert overall['mae'] == 1 and overall['rmse'] == pytest.approx((5/3)**0.5)
    assert overall['bias'] == pytest.approx(1/3)
    assert overall['worst_key'] == ['A', 'X']
    assert result['groups'][-1]['mae'] is None


@pytest.mark.parametrize('override', [dict(reference_unit='mol/kg'), dict(keys=['gas']),
    dict(group_by='ref'), dict(reference='pred'), dict(reference='missing')])
def test_incompatible_pairs(tmp_path, override):
    with pytest.raises(ValueError):
        compare(tmp_path, **{**table(tmp_path), **override})


@pytest.mark.parametrize('record', ['A,X,1,2', 'D,Y,nan,4', 'D,X,1,inf', ',X,1,1', 'F,Y,4'])
def test_bad_records(tmp_path, record):
    args = table(tmp_path)
    with open(args['data_csv'], 'a') as out:
        out.write(record+'\n')
    with pytest.raises(ValueError):
        compare(tmp_path, **args)


def test_cross_conversation_rejected(tmp_path):
    other = tmp_path / 'other'
    other.mkdir()
    with pytest.raises(PermissionError):
        compare(other, **table(tmp_path))


def test_discovery_is_scoped():
    from agents.project_skills import match
    assert 'paired-comparison' in match('分气体计算 MAE 和 RMSE')
    assert 'paired-comparison' not in match('run_analysis_sandbox')


@pytest.mark.parametrize('tamper', [False, True])
def test_sandbox_join_feeds_verified_metrics(factory, tmp_path, monkeypatch, tamper):
    from agents import registry, workspace
    root = tmp_path / 'runs/tester/c1'
    out = root / 'analysis'
    artifact = out / 'artifacts/pairs.csv'
    script = """import csv, json
guide = json.load(open('/inputs/guidance_index.json'))[0]
assert guide['path'] == 'paired-comparison' and 'missing' in open(guide['sandbox_path']).read()
def index(name):
    with open('/inputs/' + name + '.csv') as source:
        return {(r['id'], r['gas']): r['value'] for r in csv.DictReader(source)}
pred, ref = index('prediction'), index('reference')
with open('/output/pairs.csv', 'w') as dest:
    writer = csv.writer(dest)
    writer.writerow(['id', 'gas', 'pred', 'ref'])
    for key in sorted(pred.keys() | ref.keys()):
        writer.writerow([*key, pred.get(key), ref.get(key)])
"""
    files = [dict(input_id=k, format='csv', path=str(root / (k+'.csv'))) for k in ('prediction', 'reference')]
    producer = node('align', tool='run_analysis_sandbox', outputs=[str(artifact)], args=dict(
        script=script, input_files=files, output_dir=str(out), network_access=False, guidance_files=['paired-comparison'],
        declared_outputs=[dict(name='pairs.csv', format='csv', required_columns=['id', 'gas', 'pred', 'ref'])]))
    consumer = node('metrics', tool='compare_paired_metrics', deps=['align'], args=dict(
        data_csv=str(artifact), keys=['id', 'gas'], prediction='pred', reference='ref',
        prediction_unit='mol/L', reference_unit='mol/L', group_by='gas'))
    consumer['input_bindings'] = {'data_csv': {'step_id': 'align', 'output_index': 0}}
    rt = factory([producer, consumer])
    for module in (registry, workspace):
        monkeypatch.setattr(module, 'get_config', lambda: rt.main.config)
    (root/'prediction.csv').write_text('id,gas,value\nA,X,2\nB,X,7\n')
    (root/'reference.csv').write_text('id,gas,value\nB,X,6\nC,X,1\nA,X,4\n')
    rt.start(1)
    rt.tick()
    rt.futures['align'].result(timeout=30)
    assert rt.snapshot()['nodes']['align']['status'] == 'succeeded'
    observed = rt.inspect_workflow_result('align')
    assert observed['status'] == 'inspected' and not observed['scientific_acceptance']
    assert observed['artifact_observations'][0]['path'] == str(artifact)
    assert rt.inspect_workflow_result('metrics')['status'] == 'not_ready'
    if tamper:
        artifact.write_text('id,gas,pred,ref\nA,X,1,1\n')
    rt.tick()
    rt.futures['metrics'].result(timeout=15)
    n = rt.snapshot()['nodes']['metrics']
    if tamper:
        assert n['status'] == 'failed' and 'artifact bytes changed' in n['error']
    else:
        assert n['status'] == 'succeeded', n.get('error')
        metrics = n['result']['overall']
        assert metrics['mae'] == 1.5 and metrics['missing'] == 1
        assert rt.inspect_workflow_result('metrics')['metrics']['overall'] == metrics
        before = rt.snapshot()
        for key in ('metrics', 'align'):
            receipt = rt.finish_node(key, [], 'Repeated completion request')
            assert receipt['already_finished'] and not receipt['scientific_acceptance']
        assert rt.snapshot() == before
        from agents.scientific_review import native_result_sources
        from agents.answer_delivery import covered_completion_notices, draft_identity
        state = rt.snapshot()
        sources = native_result_sources(state, root / 'evidence')
        assert {s['step_id'] for s in sources} == {'align', 'metrics'}
        bindings = [dict(step_id=k, token=n['token']) for k,n in state['nodes'].items()]
        review = dict(payload=dict(native_result_sources=sources, native_bindings=bindings,
                                   runtime_completed=True))
        delivery = draft_identity('tester', 'c1', 'turn', state['goal_contract'], 'done', review)
        parent = f'runtime:{rt.workflow_id}:start:1'
        decision = dict(next_action='verified_complete', scientific_review={'passed': True})
        event = dict(kind='supervisor_review', event_id=parent+':review',
                     payload=dict(parent_event_id=parent, supervisor_decision=decision))
        assert covered_completion_notices([event], state, delivery)
        decision['suggested_changes'] = ['fix']
        assert not covered_completion_notices([event], state, delivery)
        decision.pop('suggested_changes')
        delivery['sources'] = [(p, h) for p, h in delivery['sources'] if p != n['result_ref']['evidence_path']]
        assert not covered_completion_notices([event], state, delivery)
        artifact.write_text('id,gas,pred,ref\nA,X,1,1\n')
    for key in ('align', 'metrics') if not tamper else ('align',):
        with pytest.raises(ValueError):
            rt.inspect_workflow_result(key)
        with pytest.raises(ValueError):
            rt.finish_node(key, [], 'Repeated completion request')


def test_local_analysis_approved_once_without_cluster_authority(tmp_path, monkeypatch):
    from agents import task_line
    from agents.config import AgentConfig
    from agents.defns import ORCHESTRATOR
    from agents.goal_contract import GoalContract
    from agents.session import Session
    store = task_line.TaskLineStore(str(tmp_path/'lines.json'))
    store.begin_line('c', username='u', conv_id='c')
    monkeypatch.setattr(task_line, 'get_store', lambda: store)
    root = tmp_path/'runs/u/c'
    root.mkdir(parents=True)
    s = Session(config=AgentConfig(project_root=tmp_path))
    s._current_line_id = 'c'
    s.current_agent = ORCHESTRATOR
    s.goal_contract = GoalContract.from_user_message('直接分析乙烯乙烷误差，交付对比 CSV，不提交新的模拟。')
    assert s.goal_contract.execution_mode == 'prepare_only'
    starts = []
    s._on_workflow_start = lambda version, **kw: starts.append(version) or {'scheduled': True}
    assert s._chain_required_block('compare_paired_metrics')
    assert not s._chain_required_block('read_file')
    spec = node('compare', tool='compare_paired_metrics', args=table(root))
    spec['description'] = 'Compare the two columns by gas'
    draft = s._record_workflow_draft([spec], 'Inspect paired coverage and prediction errors')
    result = s._propose_workflow_patch(0, 'Use existing data only', draft_version=draft['version'])
    assert result['status'] == 'approved' and starts == [1]
    assert not s.goal_contract.execution_authorized
    assert not s.goal_contract.guard_tool_call('run_cdft', {'action': 'pipeline'})[0]
    assert s._chain_required_block('compare_paired_metrics')


@pytest.mark.parametrize('query', ['只读核对，请勿导出CSV，不提交作业。',
                                    '不提交作业，不要导出 CSV。',
                                    'Only inspect logs. Do not submit jobs or export CSV.'])
def test_no_delivery_inferred_from_negative_request(query):
    from agents.goal_contract import GoalContract
    assert GoalContract.from_user_message(query).execution_mode == 'read_only'


def test_readonly_input_echo_is_repaired_before_execution(tmp_path):
    from agents.registry import get_registry
    from agents.workflow_compiler import compile_workflow_changes
    from agents.workflow_patch import WorkflowContractError
    root = tmp_path / 'runs/u/c'
    root.mkdir(parents=True)
    args = table(root)
    spec = node('metrics', tool='compare_paired_metrics', args=args, outputs=[args['data_csv']])
    changes = [dict(step_id='metrics', operation='upsert', node=spec)]
    compiled = compile_workflow_changes(changes, get_registry(), tmp_path, root)
    assert compiled.changes[0]['node']['expected_outputs'] == []
    spec['expected_outputs'] = [str(root/'new.csv')]
    with pytest.raises(WorkflowContractError, match='receipt'):
        compile_workflow_changes(changes, get_registry(), tmp_path, root)


def test_preparation_status_is_visible_without_submission_permission(factory):
    from agents.workflow_reply_facts import current_task_status, tracked_plan
    rt = factory([node('read')])
    goal = rt.main.goal_contract
    goal.execution_authorized = False
    goal.execution_mode = 'prepare_only'
    rt.start(1)
    state = rt.snapshot()
    facts = current_task_status(state, username='tester', conv_id='c1',
                                goal=goal.to_dict(), evidence_root=rt.root/'evidence')
    assert facts['counts'] == {'pending': 1} and not facts['complete']
    assert not tracked_plan(dict(goal.to_dict(), approved_nodes=[dict(tool='ml_train', arguments={})]))



def test_local_progress_skips_only_correlated_start_and_patch(factory, tmp_path):
    from agents.lifecycle import native_progress_receipt
    rt = factory([node('metrics', tool='compare_paired_metrics', args=dict(
        data_csv=str(tmp_path/'unused.csv'), keys=['id'], prediction='a', reference='b',
        prediction_unit='K', reference_unit='K'))])
    rt.start(1)
    state = rt.snapshot()
    event = dict(kind='workflow_started', event_id=f'runtime:{rt.workflow_id}:start:1',
                 supervisor='pending', payload=dict(runtime_id=rt.workflow_id, plan_version=1))
    assert not native_progress_receipt(event, state)
    state['nodes']['metrics']['status'] = 'running'
    assert native_progress_receipt(event, state)
    assert not native_progress_receipt(dict(event, event_id='stale'), state)
    patch = dict(kind='plan_patch_applied', supervisor='pending', event_id='e', payload=dict(
        main_already_handling=True, initial_user_authorized=True, patch=dict(new_version=1)))
    assert native_progress_receipt(patch, state)
    assert not native_progress_receipt(dict(patch, kind='worker_completed'), state)
    state['nodes']['metrics']['status'] = 'failed'
    assert not native_progress_receipt(event, state)
    assert not native_progress_receipt(patch, state)


def test_sandbox_guidance_ids_are_not_arbitrary_paths():
    from agents.result_guidance import sandbox_guidance
    names = ['paired-comparison', 'result-guidance/evidence-closure.md']
    pages = sandbox_guidance(names)
    assert [p['path'] for p in pages] == names
    assert all(p['sha256'] == hashlib.sha256(p['text'].encode()).hexdigest() for p in pages)
    for invalid in [['../README.md'], ['unknown-skill'], ['paired-comparison']*2]:
        with pytest.raises(ValueError):
            sandbox_guidance(invalid)
