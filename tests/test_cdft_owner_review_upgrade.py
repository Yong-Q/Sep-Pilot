"""Upgrade only blocked legacy file-only diagnostics. No acceptance or job mutation."""
import copy
import hashlib
import json

import pytest

from agents.state_io import json_transaction
from agents.workflow_review_stage import WorkflowReviewStage
from tests.test_readonly_orphan_recovery import factory, node


def blocked(factory, *, upgraded=False, changed=None):
    rt = factory([node('inspect')])
    rt.start(1)
    token = rt.store.claim(rt.workflow_id, 'inspect')['token']
    with json_transaction(rt.store.path) as data:
        state = data['workflows'][rt.workflow_id]
        current = state['nodes']['inspect']
        current.update(status='prefinish', tool_returned=True, jobs_confirmed_terminal=True,
                       job_ids=['123'], token=token, attempt_id='attempt',
                       result_ref={'call_id':'submit'}, validation_dossier={'verdict':'pass','evidence_call_id':'dossier'})
        current['contract'].update(tool='run_cdft',arguments={'action':'submit'})
        state['goal_contract']['approved_nodes']=[copy.deepcopy(current['contract'])]
    from agents.goal_contract import GoalContract
    rt.main.goal_contract = GoalContract.from_dict(rt.snapshot()['goal_contract'])
    stage = WorkflowReviewStage(rt)
    event = stage.observe('inspect')
    binding = event['payload']['review_binding']
    facts = dict(cdft_completion={'verdict':'pass','all_materials_valid':changed!='partial'},
                 cdft_native={'job_ownership_verified':False,'producer_authentication_required':True})
    result = {k:binding[k] for k in ('workflow_id','step_id','attempt_id','token','plan_version','goal_version','job_ids')}
    result.update(status='inspected',read_only=True,owner=[rt.username,rt.conv_id],
                  contract=current['contract'],source_execution_call_id='submit',method_facts=facts)
    if changed=='new_report':
        result['controller_evidence']={}
    if changed=='foreign':
        result['owner'][0]='other'
    payload = json.dumps(result)
    file = rt.root/'evidence'/'oldreview.json'
    file.parent.mkdir(exist_ok=True)
    file.write_text(json.dumps(dict(call_id='oldreview',tool='inspect_workflow_result',
                                   params={'step_id':'inspect'},result=payload,failed=False)))
    receipt = dict(call_id='oldreview',evidence_path=str(file),
                   result_sha256='0'*64 if changed=='digest' else hashlib.sha256(payload.encode()).hexdigest())
    with json_transaction(rt.store.path) as data:
        state=data['workflows'][rt.workflow_id]
        record=next(iter(state['scientific_owner_reviews'].values()))
        if not upgraded:
            record.pop('diagnostic_version')
        record.update(phase='blocked',rounds=1,result={'review':dict(
            status='incomplete',review_binding=binding,evidence_calls=[receipt],finish_request=None,
            scientific_acceptance=False,applied=False)})
        if changed=='lease':
            record['lease']={'id':'live'}
        if changed=='exhausted':
            record['rounds']=2
        if changed=='pause':
            state['user_paused']=True
        if changed=='replaced':
            state['nodes']['inspect']['attempt_id']='replacement'
        if changed=='failed':
            state['nodes']['inspect']['validation_dossier']['verdict']='fail'
    return stage,event


def test_one_fresh_event_keeps_first_review_and_cannot_accept(factory):
    stage,old=blocked(factory)
    before=stage.runtime.snapshot()
    events=stage.recover()
    assert len(events)==1 and events[0]!=old['event_id']
    after=stage.runtime.snapshot()
    record=next(iter(after['scientific_owner_reviews'].values()))
    assert after['nodes']==before['nodes'] and after['goal_contract']==before['goal_contract']
    assert record['phase']=='required' and record['rounds']==1
    assert record['previous_diagnostic_result']==next(iter(before['scientific_owner_reviews'].values()))['result']
    assert not record['scientific_acceptance']
    assert after['outbox'][events[0]]['sent'] is False
    assert not stage.current_event(old) and stage.current_event(record['event'])
    assert stage.recover(observed_state=before)==[] and stage.recover()==[]
    assert stage.runtime.snapshot()==after


@pytest.mark.parametrize('change',['lease','exhausted','pause','replaced','failed','current',
                                  'new_report','foreign','digest','partial'])
def test_other_reviews_are_untouched(factory,change):
    stage,_=blocked(factory,upgraded=change=='current',changed=change)
    before=stage.runtime.snapshot()
    assert stage.recover()==[]
    assert stage.runtime.snapshot()==before
