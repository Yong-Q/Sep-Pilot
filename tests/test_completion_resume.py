import copy
import hashlib
from types import SimpleNamespace

import pytest

from agents.answer_delivery import digest
from agents.completion_resume import pending_completion
from agents.parallel_workflow import WorkflowStore
from agents.workflow_reply_facts import current_task_status


@pytest.fixture
def interrupted(tmp_path, monkeypatch):
    root = tmp_path/'runs/u/c/evidence'
    root.mkdir(parents=True)
    path = root/'call.json'
    path.write_bytes(b'{}')
    workflow = WorkflowStore.identity('u','c')
    contract = dict(tool='run_analysis_sandbox', step_id='summary', arguments={'network_access':False})
    goal = dict(version=1, approved_plan_version=3, execution_authorized=True, approved_nodes=[contract])
    node = dict(status='running', token='attempt1', contract=copy.deepcopy(contract), job_ids=[],
                origin_goal_version=1, execution_plan_version=3, result_ref={'call_id':'call'},
                evidence_call={'call_id':'call','failed':False})
    state = dict(username='u',conv_id='c',goal_contract=copy.deepcopy(goal),plan_version=3,
                 nodes={'summary':node},status='active')
    prior = current_task_status(state,username='u',conv_id='c',goal=goal,evidence_root=root)
    delivery = dict(phase='published',review_status='not_required',workflow_status=prior,
                    workflow_status_sha256=digest(prior))
    actor = SimpleNamespace(task_complete=False,context={'answer_delivery':delivery},_evidence_root=root,
                            goal_contract=SimpleNamespace(to_dict=lambda:copy.deepcopy(goal)))
    node.update(status='succeeded',tool_returned=True,phase='finish')
    state['status']='completed'
    identity=f'runtime:{workflow}:attempt1:succeeded'
    payload=dict(runtime_id=workflow,workflow_id='c',runtime_completed=True,step_id='summary',
                 plan_version=3,origin_goal_version=1,correlation_token=node['token'],
                 result_ref=node['result_ref'],evidence_call=node['evidence_call'])
    event=dict(event_id=identity,kind='worker_completed',main_chat='pending',supervisor='pending',
               payload=copy.deepcopy(payload))
    state['outbox']={identity:dict(kind=event['kind'],event_id=identity,sent=True,payload=payload)}
    def sources(*args,**kwargs):
        assert kwargs['selected_steps']=={'summary'}
        return [dict(step_id='summary',path=str(path),sha256=hashlib.sha256(b'{}').hexdigest())]
    monkeypatch.setattr('agents.scientific_review.native_result_sources',sources)
    return event,state,actor


@pytest.mark.parametrize('changed', ['none','retry','owner','new_goal','plan','source','event','payload',
    'outbox','token','status','already','review','unapproved','question','hold','contract','pause','step','old_status'])
def test_only_existing_unanswered_current_result_is_recovered(interrupted,changed):
    event,state,actor=interrupted
    if changed=='owner':state['username']='other'
    if changed=='retry':event['main_chat']='retry'
    if changed=='new_goal':state['goal_contract']['version']=10
    if changed=='plan':state['plan_version']=2
    if changed=='source':(actor._evidence_root/'call.json').write_text('changed')
    if changed=='event':event['event_id']='unrelated'
    if changed=='payload':event['payload']['runtime_completed']=False
    if changed=='outbox':state['outbox']={}
    if changed=='token':state['nodes']['summary']['token']='other'
    if changed=='status':state['nodes']['summary']['status']='failed'
    if changed=='already':actor.task_complete=True
    if changed=='review':actor.context['answer_delivery']['review_status']='verified'
    if changed=='unapproved':actor._pending_workflow_patch={'new_version':4}
    if changed=='question':actor._pending_user_interaction={'tool':'user_decision'}
    if changed=='hold':actor._waiting_for_user_input=True
    if changed=='contract':state['nodes']['summary']['contract']['arguments']['network_access']=True
    if changed=='pause':state['user_paused']=True
    if changed=='step':event['payload']['step_id']='other'
    if changed=='old_status':actor.context['answer_delivery']['workflow_status']['complete']=True
    assert pending_completion(event,state,actor,'u','c') == (changed in ('none','retry'))


def test_restart_dispatch_claim_is_not_archived_by_next_sweep(interrupted, monkeypatch):
    import asyncio
    from agents.lifecycle import LifecycleStore
    from agents import job_watch
    monkeypatch.setattr(job_watch.JobWatch, 'start', lambda self:self)
    import api

    event,state,actor=interrupted
    store=LifecycleStore(actor._evidence_root.parent/'lifecycle.json')
    store.initialize()
    identity=event['event_id']
    store.emit(event['kind'],event['payload'],event_id=identity)
    actor._lifecycle_store=store
    actor._runtime_snapshot=lambda: copy.deepcopy(state)
    actor.goal_contract.version=1
    actor._pending_workflow_patch=None
    actor._pending_user_interaction=None
    actor._awaiting_plan_approval=False
    actor._current_line_id='c'
    conv=SimpleNamespace(username='u',conv_id='c',session=actor,current_uid='pre_restart',
                         interrupt_requested=False,interrupt_message='',is_processing=False,last_progress_at=0)
    runtime=SimpleNamespace(tick=lambda *args:None)
    monkeypatch.setattr(api,'_ensure_workflow_runtime',lambda _:runtime)
    monkeypatch.setattr(api,'_watch',SimpleNamespace(list=lambda:[]))
    monkeypatch.setattr(api,'_PROCESS_STARTED_AT',store.snapshot()['events'][identity]['time']+1)
    scheduled=[]
    monkeypatch.setattr(api,'_schedule_lifecycle',lambda coro:scheduled.append(coro))
    def dispatch():
        asyncio.run(api._dispatch_conversation_lifecycle('u',conv,store))
    try:
        dispatch()
        first=store.snapshot()['events'][identity]
        assert first['supervisor']=='processing' and first['main_chat']=='pending'
        dispatch()
        assert store.snapshot()['events'][identity]==first
        store.receipt(identity,'supervisor','delivered',{'next_action':'verified_complete'})
        dispatch()
        second=store.snapshot()['events'][identity]
        assert second['main_chat']=='processing' and conv.is_processing
        dispatch()
        assert store.snapshot()['events'][identity]==second
        assert len(scheduled)==2
    finally:
        for coro in scheduled:
            coro.close()
