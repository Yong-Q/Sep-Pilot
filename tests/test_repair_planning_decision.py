"""The repair planner must produce an evidence-based decision after inspection."""
from types import SimpleNamespace

import pytest

from agents.session import Session


def block(kind, **fields):
    return SimpleNamespace(type=kind, **fields)


@pytest.mark.parametrize('final,expected', [
    (block('tool_use', name='record_repair_decision', id='decision', input={
        'status':'proposed','change':'Use the actual CSV column.','validation':'Check the output row.'}), 'proposed'),
    (block('tool_use', name='record_repair_decision', id='decision', input={
        'status':'blocked','reason':'Field units are unknown.'}), 'blocked'),
    (block('text', text='<tool_use name="run_analysis_sandbox"/>'), 'blocked'),
    (block('tool_use', name='record_repair_decision', id='decision', input={
        'status':'proposed','change':'Change the data.'}), 'blocked'),
])
def test_final_decision_after_batched_inspection(final, expected):
    seen = []
    calls = []
    memory = SimpleNamespace(tool_call_log=calls,
                             record_tool_call=lambda role, tool, args, encoded, failed: calls.append({'call_id':str(len(calls))}))
    def model(role, *, repair_decision_only=False):
        seen.append((role.name,repair_decision_only))
        if repair_decision_only:
            assert not role.functions
            return SimpleNamespace(content=[final])
        return SimpleNamespace(content=[block('tool_use',name='inspect_path',id=f'call{i}',input={}) for i in range(8)])
    actor = SimpleNamespace(memory=memory, messages=[], registry=SimpleNamespace(execute_dict=lambda *_:{}),
                            _interrupt_requested=lambda:False, _checkpoint=lambda *_:None, _call_api=model)
    event = {'kind':'worker_failure_recovery','payload':{'failure_recovery':{
        'stage':'repair','role':'repair_planner','incident_id':'incident'}}}
    outcome = Session.run_failure_repair_stage(actor,event)
    assert seen == [('patcher',False),('patcher',True)]
    assert outcome['status'] == expected
    assert len(calls)==8 and outcome['retry_granted'] is False and outcome['repair_applied'] is False
    if final.type=='tool_use':
        assert actor.messages[-1]['content'][0]['tool_use_id']=='decision'


@pytest.fixture
def queued_patch():
    from agents.watch_context import clear_context, set_context
    from copy import deepcopy
    owner = {'username':'tester','conv_id':'repair'}
    recovery = {'stage':'patch','incident_id':'i','epoch':'generation','revision':3,
                'evidence_call_ids':['observed']}
    payload = {'step_id':'analyze','failure_recovery':recovery}
    event = {'event_id':'id','kind':'worker_failure_recovery','payload':payload}
    plan = {'planning_only':True,'retry_granted':False,'proposal':{
        'target_role':'patcher','request':'Use the observed column and check output rows.'},
        'evidence':[{'call_id':'observed'}]}
    goal = {'version':1}
    state = {**owner,'plan_version':1,'goal_contract':goal,
        'outbox':{'id':deepcopy(event)},'nodes':{'analyze':{'status':'failed','token':'t'}},
        'failure_recovery':{'incidents':{'i':{'phase':'repair_execution_required','owner':owner,
            'epoch':'generation','event_revision':3,'plan_version':1,'token':'t','repair_plan':plan}}}}
    session = SimpleNamespace(_runtime_snapshot=lambda:state, goal_contract=SimpleNamespace(to_dict=lambda:goal))
    set_context(**owner)
    try:
        yield session, state, event
    finally:
        clear_context()


def test_patch_handoff_rehydrates_persisted_proposal_without_changing_mailbox(queued_patch):
    from agents.failure_recovery import patch_handoff_view
    actor,state,event=queued_patch
    result=patch_handoff_view(actor,event)['payload']['repair_handoff']
    assert result['planner_recommendation']=='Use the observed column and check output rows.'
    assert result['evidence_call_ids']==['observed']
    assert not any(result[k] for k in ('retry_granted','repair_applied','repair_verified'))
    assert 'repair_handoff' not in event['payload']
    assert 'repair_handoff' not in state['outbox']['id']['payload']


@pytest.mark.parametrize('mutation',['owner','token','epoch','evidence','missing_call_id','pause','plan','phase','review'])
def test_stale_patch_handoff_is_never_replayed(queued_patch, mutation):
    from agents.failure_recovery import StaleRepairHandoff, patch_handoff_view
    actor,state,event=queued_patch
    incident=state['failure_recovery']['incidents']['i']
    if mutation=='owner': state['username']='another_owner'
    if mutation=='token': state['nodes']['analyze']['token']='other'
    if mutation=='epoch': incident['epoch']='old'
    if mutation=='evidence': incident['repair_plan']['evidence'][0]['call_id']='other'
    if mutation=='missing_call_id': incident['repair_plan']['evidence']=[{}]
    if mutation=='pause': state['user_paused']=True
    if mutation=='plan': state['plan_version']=2
    if mutation=='phase': incident['phase']='blocked'
    if mutation=='review': event.update(kind='supervisor_review',payload={**event['payload'],'parent_event_id':'id'})
    with pytest.raises(StaleRepairHandoff):
        patch_handoff_view(actor,event)


def test_patch_resume_does_not_inherit_previous_user_turn(queued_patch, monkeypatch):
    from agents.config import AgentConfig
    from agents.control_policy import require_user_control_source
    from agents.session import Session
    from agents.watch_context import get_context

    view, state, event = queued_patch
    session = Session(config=AgentConfig(api_key='test'))
    session._runtime_snapshot = view._runtime_snapshot
    session.goal_contract.execution_authorized = True
    state['goal_contract'] = session.goal_contract.to_dict()
    session._set_control_source('Earlier approval for a different operation')
    session._operations_authority = {'stale': True}

    def receive(_):
        assert session._control_source['turn_id'] == event['event_id']
        with pytest.raises(PermissionError):
            require_user_control_source(session._control_source, get_context())
        assert session._operations_authority is None
        return 'Ready for controller and user review'

    monkeypatch.setattr(session, '_execute_loop', receive)
    assert session.resume_lifecycle_event(event) == 'Ready for controller and user review'
