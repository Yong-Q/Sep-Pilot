"""Display a recorded dispatch ID only when every original allocation fact matches."""
import copy

import pytest

from agents.native_resource_carry import view_contract_matches, view_contract_status
from agents.workflow_view import authoritative_line


def case():
    request=dict(nodelist='gpu2',partition='gpu',num_processes=2,memory_mb=4096,walltime='00:30:00')
    args=dict(request,action='submit',gases=['Xe'],temperature=295)
    contract=dict(step_id='calc',agent='analyst',tool='run_cdft',depends_on=[],arguments=args)
    incoming=copy.deepcopy(contract)
    incoming['arguments']['resource_review_id']='dispatch'
    allocation=dict(nodelist='gpu2',partition='gpu',cpus=2,memory_mb=4096,resource_review_id='dispatch',
                    evidence_call_ids=['health'],goal_version=1,budget_final=True)
    review=dict(status='ready',resource_review_id='dispatch',resource_allocations={'calc':copy.deepcopy(allocation)},
                evidence_call_ids=['health'],evidence_calls=[dict(call_id='health',failed=False)])
    result=dict(submitted=True,job_id='42',execution_resources=request,
                submission_receipt=dict(native_adapter_verified=True,status='submitted',job_ids=['42']))
    node=dict(contract=contract,status='succeeded',phase='finish',job_ids=['42'],node_verification={'ok':True},
              tool_returned=True,jobs_confirmed_terminal=True,execution_plan_version=1,origin_goal_version=1,
              resource_review=review,resource_allocation=allocation,result=result,
              effective_arguments=copy.deepcopy(incoming['arguments']))
    goal=dict(execution_authorized=True,approved_nodes=[copy.deepcopy(contract)],approved_plan_version=1,version=1)
    return dict(nodes={'calc':node},goal_contract=goal,plan_version=1),incoming


def test_displayed_dispatch_id_is_not_a_contract_mutation_or_an_execution_grant():
    state,step=case()
    before=copy.deepcopy((state,step))
    shown=authoritative_line({'steps':[step]},state)['steps'][0]
    assert shown['done'] and shown['resource_contract_status']=='dispatch_review_id_confirmed'
    assert shown['effective_walltime_status']=='matches_submission_request'
    assert shown['science_contract_status']=='matches'
    assert shown['resource_contract_changed_fields']==['resource_review_id']
    assert not view_contract_matches(state,'calc',step)
    assert (state,step)==before


@pytest.mark.parametrize('change',['authority','approved_id','changed_id','unconfirmed','mismatched_review',
                                   'withdrawn','allocation','evidence','walltime','memory','job','token',
                                   'other_tool','temperature','pending','current_goal'])
def test_unsupported_or_inconsistent_receipt_never_upgrades_status(change):
    state,step=case()
    node=state['nodes']['calc']
    if change=='authority':
        state['goal_contract']['execution_authorized']=False
    elif change=='approved_id':
        node['contract']['arguments']['resource_review_id']='previous'
    elif change=='changed_id':
        step['arguments']['resource_review_id']='extra'
    elif change=='unconfirmed':
        node['jobs_confirmed_terminal']=False
    elif change=='mismatched_review':
        node['resource_review']['resource_review_id']='previous'
    elif change=='withdrawn':
        node['resource_review']['status']='revoked'
    elif change=='allocation':
        node['resource_review']['resource_allocations']['calc']['memory_mb']=2048
    elif change=='evidence':
        node['resource_review']['evidence_calls'][0]['failed']=True
    elif change=='walltime':
        node['result']['execution_resources']['walltime']='72:00:00'
    elif change=='memory':
        node['effective_arguments']['memory_mb']=2048
    elif change=='job':
        node['result']['submission_receipt']['job_ids']=['7']
    elif change=='token':
        node['node_verification']=None
    elif change=='other_tool':
        step['tool']=node['contract']['tool']='submit_job'
    elif change=='temperature':
        step['arguments']['temperature']=301
    elif change=='pending':
        node['status']='prefinish'
    current=dict(state['goal_contract'],version=2) if change=='current_goal' else None
    shown=view_contract_status(state,'calc',step,current)
    assert shown['execution_acceptance_status']!='contract_accepted'
    assert not shown['contract_matches_execution']
