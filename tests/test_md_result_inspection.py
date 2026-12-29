"""Only completed, source-bound MD attempts support the extra read-only tool."""
import copy
import hashlib
from types import SimpleNamespace

import pytest

from agents.workflow_result_inspection import inspect_workflow_result, native_inspection_kind


@pytest.fixture
def owned(tmp_path, monkeypatch):
    root = tmp_path/'runs/u/c'
    work = root/'md'
    work.mkdir(parents=True)
    receipt = work/'solver.log'
    receipt.write_bytes(b'owned observations')
    entry = dict(path=str(receipt),sha256=hashlib.sha256(receipt.read_bytes()).hexdigest())
    args = dict(mode='md',output_dir=str(work))
    contract = dict(step_id='stage',tool='run_md_optimize',arguments=args)
    result = dict(submitted=True,job_id='27',work_dir=str(work))
    goal = dict(approved_plan_version=1,version=1,approved_nodes=[copy.deepcopy(contract)])
    node = dict(contract=contract,job_ids=['27'],status='succeeded',tool_returned=True,
                attempt_id='a',token='lease',recovery_key='key',jobs_confirmed_terminal=True,
                validation_dossier={'verdict':'pass'},result=result)
    state = dict(plan_version=1, username='u', conv_id='c', goal_contract=goal,nodes={'stage':node})
    watch = dict(job_id='27',username='u',conv_id='c',attempt_id='a',recovery_key='key',
                 terminal=True,state='COMPLETED',failed=False,tool=contract['tool'],
                 work_dir=str(work),node='worker')
    ledger = dict(attempt_id='a',tool=contract['tool'],status='completed',job_ids=['27'],
                  params=copy.deepcopy(args),last_result=copy.deepcopy(result))
    source = dict(method_facts={'md_native':dict(production_thermo={'sample_count':12},
                  result_dir=str(work), artifacts={'solver.log':entry})},
                  call_id='verified-source',controller_evidence=dict(reported_node='worker'))
    main = SimpleNamespace(goal_contract=SimpleNamespace(to_dict=lambda:copy.deepcopy(goal)),
                           _awaiting_plan_approval=False,_pending_workflow_patch=None)
    runtime = SimpleNamespace(username='u',conv_id='c',root=root,main=main,
                              job_watch=SimpleNamespace(get=lambda k:watch),snapshot=lambda:copy.deepcopy(state))
    monkeypatch.setattr('agents.recovery.RecoveryGate',lambda **kw:
                        SimpleNamespace(snapshot=lambda:{'key':copy.deepcopy(ledger)}))
    def read(*args,**kwargs):
        assert kwargs['selected_steps']=={'stage'}
        return [copy.deepcopy(source)]
    monkeypatch.setattr('agents.scientific_review.native_result_sources',read)
    monkeypatch.setattr('agents.result_delivery.verified_producer_result',lambda *a:copy.deepcopy(result))
    return runtime,node,state,watch,ledger,receipt


def test_reads_current_md_without_enabling_new_finish_authority(owned):
    rt,node,state,watch,ledger,receipt=owned
    before=copy.deepcopy((state,watch,ledger))
    assert native_inspection_kind(node['contract']) is None
    result=inspect_workflow_result(rt,'stage')
    assert result['status']=='inspected' and result['read_only'] and not result['executed']
    assert result['scientific_acceptance_unchanged'] and result['no_resubmission']
    assert result['method_facts']['md_native']['production_thermo']['sample_count']==12
    assert before==(state,watch,ledger)


def test_no_inspection_for_active_or_non_md_attempt(owned):
    rt,node,state,watch,ledger,receipt=owned
    for phase in ('pending','running','waiting_jobs','prefinish','failed','uncertain'):
        node['status']=phase
        assert inspect_workflow_result(rt,'stage')['status']=='not_ready'
    node['contract']['arguments']['mode']='single'
    assert inspect_workflow_result(rt,'stage')['status']=='unsupported'


@pytest.mark.parametrize('case', ['owner','watch','contract','ledger','terminal','failed','sha','stale',
                                  'approval','dossier','attempt','result','resource','race','pause','place'])
def test_rejects_unbound_receipts_and_late_changes(owned,case,monkeypatch):
    rt,node,state,watch,ledger,receipt=owned
    if case=='owner':state['username']='other'
    if case=='watch':watch['conv_id']='another'
    if case=='contract':node['contract']['arguments']['temperature']=360
    if case=='ledger':ledger['status']='uncertain'
    if case=='terminal':watch['terminal']=False
    if case=='failed':watch['failed']=True
    if case=='sha':receipt.write_bytes(b'mutated observations')
    if case=='stale':node['token']='changed'
    if case=='approval':state['goal_contract']['approved_plan_version']=2
    if case=='dossier':node['validation_dossier']['verdict']='recover'
    if case=='attempt':node['attempt_id']='other'
    if case=='result':ledger['last_result']['job_id']='999'
    if case=='resource':ledger['params']['n_procs']=777
    if case=='pause':rt.main._pending_workflow_patch={'new_version':2}
    if case=='place':watch['node']='other'
    if case=='race':
        from agents import scientific_review
        real=scientific_review.native_result_sources
        def race(*args,**kwargs):
            reply=real(*args,**kwargs)
            watch.update(state='CANCELLED', failed=True)
            return reply
        monkeypatch.setattr(scientific_review,'native_result_sources',race)
    with pytest.raises((ValueError,PermissionError)):
        inspect_workflow_result(rt,'stage',expected_token='lease')
