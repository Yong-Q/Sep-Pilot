"""A reviewed native result can cover matching, already queued file-read notices."""
import copy
import hashlib
import json
import pytest

from agents.answer_delivery import (completed_notification_binding, covered_completion_notices,
    digest, draft_identity, sources_unchanged)
from agents.parallel_workflow import WorkflowStore


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


@pytest.fixture
def reader_flow(tmp_path):
    workflow = WorkflowStore.identity('u', 'c')
    goal = dict(version=3, approved_plan_version=2)
    source = str(tmp_path / 'table.csv')
    dossier_path = str(tmp_path / 'dossier.json')
    text = 'a,b\n1,2\n'
    (tmp_path / 'table.csv').write_text(text)
    (tmp_path / 'dossier.json').write_text('{}')
    contract = dict(tool='run_md_optimize', step_id='compute', arguments={})
    binding = dict(step_id='compute', token='run', job_ids=['42'], attempt_id='attempt', dossier_call_id='proof')
    dossier = dict(workflow_id=workflow, plan_version=2, step_id='compute', job_ids=['42'], attempt_id='attempt',
                   contract=contract, evidence_path=dossier_path, evidence_call_id='proof')
    producer = dict(contract=contract, token='run', status='succeeded', phase='finish', tool_returned=True,
                    origin_goal_version=3, execution_plan_version=2, jobs_confirmed_terminal=True,
                    attempt_id='attempt', job_ids=['42'], node_verification={'evidence_call_ids': ['proof']},
                    validation_dossier=dossier, artifacts={source: {'size': len(text)}})
    result = dict(content=text, offset=0, truncated=False, path=source)
    ref = dict(call_id='read-call', evidence_path='/read.json')
    call = dict(ref, failed=False, tool='read_file', params={'path': source},
                result_sha256=_sha(json.dumps(result, ensure_ascii=False)))
    reader = dict(status='succeeded', phase='finish', token='read', origin_goal_version=3, execution_plan_version=2,
                  tool_returned=True, result_ref=ref, evidence_call=call, result=result,
                  contract=dict(tool='read_file', arguments={'path': source}, depends_on=['compute']))
    state = dict(username='u', conv_id='c', nodes=dict(compute=producer, reader=reader),
                 goal_contract=goal, plan_version=2, status='completed')
    event = dict(kind='worker_completed', event_id=f'runtime:{workflow}:read:succeeded',
                 payload=dict(runtime_id=workflow, workflow_id='c', origin_goal_version=3, plan_version=2,
                              step_id='reader', correlation_token='read', result_ref=copy.deepcopy(ref),
                              evidence_call=copy.deepcopy(call), runtime_completed=False))
    evidence = dict(payload=dict(runtime_completed=True, native_bindings=[binding],
                    native_result_sources=[dict(path=source, sha256=_sha(text)),dict(path=dossier_path, sha256=_sha('{}'))]))
    draft = draft_identity('u', 'c', 'turn', goal, 'Result', evidence)
    draft.update(covered_notices=covered_completion_notices([event], state, draft),
                 review_status='verified', phase='published', publication_id=draft['draft_id'],
                 review_receipt_sha256='sha')
    return event, state, draft


def _match(event, state, draft):
    return completed_notification_binding(event, state, draft, goal_sha256=digest(state['goal_contract']))


def test_exact_reader_delivery_only_with_current_source_bytes(reader_flow, tmp_path):
    event, state, draft = reader_flow
    assert _match(*reader_flow) and sources_unchanged(draft['sources'])
    # API rehashes sources between two identity checks.
    (tmp_path / 'table.csv').write_text('different')
    assert not sources_unchanged(draft['sources'])


@pytest.mark.parametrize('mutation', [
    'paused', 'goal', 'version', 'new_attempt', 'new_token', 'unreviewed', 'wrong_dossier',
    'missing_source', 'wrong_bytes', 'new_read', 'partial_read', 'new_node', 'unbound',
    'failure', 'question', 'review', 'changes', 'processing', 'limited', 'not_queued',
    'unrelated', 'forged_notice', 'missing_proof', 'new_plan', 'new_job', 'wrong_receipt',
])
def test_reader_receipts_fail_closed(reader_flow, mutation):
    event, state, draft = reader_flow
    producer = state['nodes']['compute']
    reader = state['nodes']['reader']
    if mutation == 'paused': state['user_paused'] = True
    if mutation == 'goal': state['goal_contract']['version'] += 1
    if mutation == 'version': state['plan_version'] += 1
    if mutation == 'new_attempt': producer['attempt_id'] = 'new'
    if mutation == 'new_token': reader['token'] = 'new'
    if mutation == 'unreviewed': producer['node_verification'] = {}
    if mutation == 'wrong_dossier': producer['validation_dossier']['evidence_call_id'] = 'other'
    if mutation == 'missing_source': draft['sources'] = draft['sources'][:1]
    if mutation == 'wrong_bytes': reader['result']['content'] = 'other'
    if mutation == 'new_read': reader['contract']['arguments']['path'] = 'other.csv'
    if mutation == 'partial_read': reader['result']['truncated'] = True
    if mutation == 'new_node': state['nodes']['other'] = dict(status='pending')
    if mutation == 'unbound': reader['contract']['depends_on'] = []
    if mutation == 'failure': event['payload']['error'] = 'failed'
    if mutation == 'question': event['payload']['requires_user'] = True
    if mutation == 'review': event['supervisor_receipt'] = dict(scientific_review={'passed': False})
    if mutation == 'changes': event['supervisor_receipt'] = dict(suggested_changes=['edit'])
    if mutation == 'processing': event['supervisor'] = 'processing'
    if mutation == 'limited': draft.update(phase='limited', review_status='insufficient_evidence')
    if mutation == 'not_queued': draft['covered_notices'] = {}
    if mutation == 'unrelated': event['kind'] = 'supervisor_review'
    if mutation == 'forged_notice': event['payload']['evidence_call']['call_id'] = 'other'
    if mutation == 'missing_proof': draft['covered_notices'][event['event_id']] = None
    if mutation == 'new_plan': producer['execution_plan_version'] = 3
    if mutation == 'new_job': producer['job_ids'] = ['43']
    if mutation == 'wrong_receipt': draft['publication_id'] = 'wrong'
    assert not _match(event, state, draft)


@pytest.mark.parametrize('mutation',['none','failed','refresh','user','changed_job','unverified','missing_source','reader'])
def test_late_md_read_after_full_delivery(reader_flow,mutation):
    from agents.md_notices import delivered_md_notice
    event,state,delivery=reader_flow
    goal=state['goal_contract']
    prod=state['nodes']['compute']
    reader=state['nodes']['reader']
    goal.update(execution_authorized=True,approved_nodes=[dict(n['contract'],step_id=k) for k,n in state['nodes'].items()])
    delivery['goal_sha256']=digest(goal)
    source=reader['result']['path']
    prod['validation_dossier'].update(verdict='pass',method_facts={'md_native':{
        'ok':True,'artifacts':{'solver.log':dict(path=source,sha256=dict(delivery['sources'])[source])}}})
    prod['result_ref']={'call_id':'md'}
    params=dict(next_action='verified_complete',reason='reviewed',evidence_refs=['md','read-call','proof'],
        suggested_changes=[{'action':'report'}],scientific_review={'passed':True,'issues':[]})
    decision=dict(params,evidence_calls=[dict(tool='supervisor_decision',agent='supervisor',failed=False,params=params)],
          authoritative_facts=dict(jobs=[dict(job_id='42',state='COMPLETED',terminal=True,failed=False)],
          runtime_status='completed',failed_recovery_keys=[],unresolved_recovery_keys=[],active_runtime_nodes=[]))
    event.update(supervisor='delivered',main_chat='pending',supervisor_receipt=decision)
    if mutation=='failed':decision['scientific_review']['passed']=False
    if mutation=='refresh':event['payload']['plan_version']+=1
    if mutation=='user':event['payload']['requires_user']=True
    if mutation=='changed_job':prod['job_ids']=['12']
    if mutation=='unverified':delivery['phase']='limited'
    if mutation=='missing_source':delivery['sources']=[t for t in delivery['sources']if t[0]!=source]
    if mutation=='reader':reader['result']['path']='alien'
    assert delivered_md_notice(event,state,delivery)==(mutation=='none')
