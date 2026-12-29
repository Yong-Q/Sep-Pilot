"""Controller ownership is established separately from material and convergence facts."""
import json
from types import SimpleNamespace

import pytest

from agents import watch_context
from agents.scientific_owner_runner import run_owner_review
from agents.session import SessionMemory
from agents.workflow_result_inspection import _cdft_resource_context
from agents.workflow_review_stage import _digest
from tests.test_cdft_partial_recovery import partial_cdft
from tests.test_parallel_workflow import factory


def test_owned_incomplete_attempt_cannot_imply_scientific_success(partial_cdft, monkeypatch):
    runtime, work, calls, _ = partial_cdft
    before = runtime.store.path.read_bytes()
    obs = runtime.inspect_workflow_result('cdft')
    binding = obs['controller_evidence']
    assert binding['job_id']=='42' and binding['attempt_id']==obs['attempt_id']
    assert binding['execution_call_id']==obs['source_execution_call_id']
    assert binding['scheduler_and_ledger_matched'] and binding['job_ownership_verified']
    parser = obs['method_facts']['cdft_native']
    assert not parser['job_ownership_verified'] and parser['producer_authentication_required']
    assert not parser['complete_material_outputs'] and not obs['scientific_convergence_established']
    owner = dict(username=runtime.username, conv_id=runtime.conv_id)
    monkeypatch.setattr(watch_context, 'get_context', lambda: owner)
    review = {k:obs[k] for k in ('workflow_id','step_id','token','attempt_id','job_ids','goal_version','plan_version')}
    review.update(**owner, producer_call_id=obs['source_execution_call_id'], dossier_call_id='dossier',
                  contract_sha256=_digest(obs['contract']), allowed_read_paths=[])
    event = dict(kind='worker_scientific_owner_review',
                 payload=dict(review_binding=review, review_contract=obs['contract']))
    actor = SimpleNamespace(_evidence_root=runtime.root/'evidence', current_agent=None,
                            memory=SessionMemory(), messages=[], _checkpoint=lambda _:None,
                            _interrupt_requested=lambda:False, _on_workflow_result_inspect=lambda _:obs)
    def respond(role):
        assert 'controller_evidence' in role.instructions
        supplied=json.loads(actor.messages[0]['content'].split('\n',1)[1])['inspection']
        assert supplied['controller_evidence']==binding and supplied['method_facts']==obs['method_facts']
        return SimpleNamespace(content=[SimpleNamespace(type='text', text='One material is missing.')])
    actor._call_api=respond
    receipt=run_owner_review(actor,event,control_valid=lambda:True)
    assert receipt['status']=='incomplete' and not receipt['scientific_acceptance']
    assert runtime.store.path.read_bytes()==before and len(calls)==1


def test_waiting_inspection_has_no_acceptance_facts(partial_cdft):
    runtime, work, calls, _=partial_cdft
    node=runtime.snapshot()['nodes']['cdft']
    runtime.store.update(runtime.workflow_id,'cdft',node['token'],{'status':'waiting_jobs'})
    obs=runtime.inspect_workflow_result('cdft')
    assert obs['status']=='not_ready' and 'controller_evidence' not in obs
    assert not obs['executed'] and len(calls)==1


@pytest.mark.parametrize('change', ['absent','not_ready','other_id','provisional','match'])
def test_resource_review_id_is_only_reported_as_matching_with_both_receipts(change):
    attempt = {'arguments': {'resource_review_id':'x'}}
    node = {'resource_review': {'status':'ready','resource_review_id':'x'},
            'resource_allocation':{'budget_final':True,'resource_review_id':'x'}}
    if change=='absent':
        attempt['arguments']={}
    elif change=='not_ready':
        node['resource_review']['status']='pending'
    elif change=='other_id':
        node['resource_allocation']['resource_review_id']='another'
    elif change=='provisional':
        node['resource_allocation']['budget_final']=False
    result=_cdft_resource_context(node,attempt)
    assert (result['status']=='matching_review_id') == (change=='match')
    assert 'approved' not in result


@pytest.mark.parametrize('change',['match','source','approval','checkpoint','call','dependency'])
def test_preparation_manifest_is_bound_to_receipt_and_original_bytes(tmp_path,change):
    import copy
    import hashlib
    from agents.report_recovery import _OwnedFiles
    from agents.workflow_result_inspection import _cdft_preparation_context
    owner = dict(username='tester',conv_id='example')
    root = tmp_path/'tester'/'example'
    (root/'evidence').mkdir(parents=True)
    (root/'workers').mkdir()
    ref = dict(call_id='abc', evidence_path=str(root/'evidence/abc.json'),
               checkpoint_path=str(root/'workers/session_checkpoint.json'))
    folder = str(root/'prepared')
    args = dict(action='inputs', input_dir=folder, gases=['N2'])
    contract = dict(step_id='prep',tool='run_cdft',arguments=args)
    inputs = [dict(path='material.dat',sha256='0'*64,bytes=25)]
    manifest = dict(items=copy.deepcopy(inputs),verification='fresh_recipe_byte_comparison',
                    input_dir=folder,native_recipe=dict(gases=['N2'],temperature=293))
    result = dict(submitted=False,input_dir=folder,input_manifest=manifest)
    call = dict(call_id='abc',time=1,agent='analyst',tool='run_cdft',params=args,
                result=json.dumps(result),failed=False)
    recorded = {k:v for k,v in call.items() if k!='result'}
    recorded.update(evidence_path=ref['evidence_path'], result_preview=call['result'][:500],
                    result_sha256=hashlib.sha256(call['result'].encode()).hexdigest())
    upstream = dict(contract=contract,result_ref=ref,result=result,status='succeeded',phase='finish')
    state = dict(nodes={'prep':upstream},goal_contract=dict(approved_nodes=[copy.deepcopy(contract)]))
    node = dict(contract=dict(depends_on=['prep'],input_bindings={'input_dir':dict(step_id='prep',output_index=0)}))
    if change=='source':
        inputs[0]['sha256']='1'*64
    elif change=='approval':
        state['goal_contract']['approved_nodes'][0]['arguments']['gases']=['Ar']
    elif change=='checkpoint':
        recorded['result_sha256']='0'*64
    elif change=='call':
        call['failed']=True
    elif change=='dependency':
        node['contract']['depends_on']=[]
    checkpoint = dict(owner=dict(owner,step_id='prep'),checkpoint_at=2,memory={'tool_call_log':[recorded]})
    (root/'evidence/abc.json').write_text(json.dumps(call))
    (root/'workers/session_checkpoint.json').write_text(json.dumps(checkpoint))
    files=_OwnedFiles(root,owner)
    try:
        inspect=lambda:_cdft_preparation_context(state,node,files,inputs,dict(input_dir=folder))
        if change=='checkpoint':
            with pytest.raises(ValueError):
                inspect()
        else:
            facts,proof=inspect()
            assert (facts['status']=='matched_preparation_manifest') == (change=='match')
            assert len(proof)==(2 if change=='match' else 0)
    finally:
        files.close()
