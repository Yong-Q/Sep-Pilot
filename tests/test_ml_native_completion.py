"""Terminal native artifact handoff with no external calls or scheduler."""
import copy
import json
from types import SimpleNamespace as NS

import pytest

from agents import ml_completion as handoff
from agents import ml_worker
from agents.lifecycle import superseded_runtime_event
from agents.membrane import DESIGN
from agents.membrane_results import verify
from agents.ml_dataset import immutable_json
from agents.ml_runtime import MLRuntime
from agents.ml_tool_adapter import _initialize
from agents.parallel_workflow import ParallelWorkflow, WorkflowStore


def make_runtime(tmp_path, monkeypatch, tool='ml_train'):
    who = {'username':'owner','conv_id':'conv'}
    root = tmp_path/'runs'/'owner'/'conv'
    work = root/'output'
    work.mkdir(parents=True)
    (root/'evidence').mkdir()
    jid = '123'
    job = dict(**who, attempt_id='attempt', recovery_key='key', job_id=jid, tool=tool,
               work_dir=str(work), terminal=True, failed=False, state='COMPLETED')
    node = dict(status='prefinish',phase='prefinish',token='claim',origin_goal_version=1,
                execution_plan_version=1,started_at=1,tool_returned=True,attempt_id='attempt',
                recovery_key='key',job_ids=[jid],jobs_confirmed_terminal=True,
                machine_output_check=True, batch_success_policy={'applied_once':True})
    rt = ParallelWorkflow.__new__(ParallelWorkflow)
    store = WorkflowStore(tmp_path/'data/state/parallel_workflows.json')
    wid = store.identity(**who)
    args = {'output_dir':str(work)}
    if tool == 'ml_train':
        source = root/'training.csv'
        source.write_text('sample_id,x,target\n'+''.join(f'm{i},{i},{i}\n'for i in range(10)))
        args.update(data_csv=str(source),target='target',model_type='Ridge',synthetic_fixture=True)
        engine = MLRuntime(root,store.path.parent/'native_ml_loops.json',
            watch={jid:job},submitter=lambda **kw: dict(submitted=True,job_id=jid))
        _initialize(engine,args,NS(project_root=tmp_path))
        monkeypatch.setattr(engine,'_context',lambda action: (job,dict(cpus=1,memory_mb=1024)))
        receipt = engine.submit('train',model_type='RIDGE',output_dir=str(work))
        monkeypatch.setenv('SLURM_JOB_ID',jid)
        monkeypatch.setenv('SLURM_CPUS_PER_TASK','1')

        def fixture_fit(data,cpus,kind):
            # Identity function, known zero validation error. Never fit on the host.
            model=dict(format='native-ridge-json-v1',target='target',unit='unspecified',
                medians=[4.5],features=['x'],mean=[0],scale=[1],coefficients=[1],intercept=0)
            split=data['split']
            return model,dict(model_type=kind,n_train=6,n_valid=2,n_test=2,valid_ids=split['valid'],
                train_ids=split['train'],test_ids_evaluated=[],test_labels_used_for_training_or_acquisition=False,
                feature_importance=[{'feature':'x','importance':1}],valid_mae=0.,valid_rmse=0.)
        monkeypatch.setattr(ml_worker,'train',fixture_fit)
        ml_worker.run_request(root,work/'request.json',receipt['request']['sha256'])
        output = work/'model.json'
    else:
        output = work/'membrane_result.json'
        common = dict(owner=who,tool=tool,attempt_id='attempt',parent=None)
        request=immutable_json(root,work/'membrane_request.json',dict(**common,
            adapter='inverse',inputs=[],request={}))
        receipt=dict(job_id=jid,submitted=True,work_dir=str(work),request_sha256=request['sha256'])
        immutable_json(root,output,dict(**common,job_id=jid,request_sha256=request['sha256'],
            schema_version=1,physical_validation=False,result=dict(mode='archive_screen',candidates=[])))
        (work/'job.done').write_text(jid)
    outputs = [{'kind':'directory','path':str(work)}] if tool=='ml_train' else [str(output)]
    contract=dict(step_id='train',tool=tool,agent='analyst',arguments=args,
                  expected_outputs=outputs,depends_on=[])
    node.update(contract=contract,result=receipt,result_ref={'call_id':'receipt'})
    dossier=dict(workflow_id=wid,plan_version=1,step_id='train',attempt_id='attempt',
        job_ids=[jid],contract=contract,evidence_call_id='audit',verdict='pass',
        inventory=dict(root=str(work),truncated=False,escaped_paths=[]),method_facts={},
        tool=tool,evidence_path=str(root/'evidence/audit.json'))
    if tool==DESIGN:dossier['method_facts']['membrane_native']=verify(root,node)
    node['validation_dossier']=dossier
    immutable_json(root,root/'evidence/receipt.json',dict(call_id='receipt',tool=tool,params=args,result=receipt,failed=False))
    immutable_json(root,root/'evidence/audit.json',dict(call_id='audit',tool='inspect_workflow_result',
        time=10,failed=False,params={'path':str(work)},result=dossier))
    (root/'recovery_state.json').write_text(json.dumps(dict(key=dict(status='completed_unverified',
        tool=tool,attempt_id='attempt',job_ids=[jid]))))
    goal=dict(version=1,execution_authorized=True,execution_mode='workflow',
        approved_plan_version=1,approved_nodes=[copy.deepcopy(contract)])
    state=dict(**who,status='active',plan_version=1,goal_contract=goal,nodes={'train':node})
    store.path.parent.mkdir(parents=True,exist_ok=True)
    store.path.write_text(json.dumps(dict(workflows={wid:state},leases={'claim':{}})))
    main=NS(config=NS(project_root=tmp_path),registry={'ml_train':NS(execute=len)},
        goal_contract=NS(to_dict=lambda:goal,version=1),_pending_user_interaction=None,
        _pending_workflow_patch=None,_interrupt_requested=lambda:False,
        _chain_jobs=lambda:[job],_checkpoint=lambda *a:None,context={})
    rt.__dict__.update(**who,main=main,root=root,store=store,workflow_id=wid,job_watch={jid:job},
        _step=lambda *a,**kw:None,_materialize_runtime_bindings=lambda:None,events=[])
    rt._emit=lambda *a:rt.events.append(a)
    return rt, state, job


@pytest.mark.parametrize('tool',['ml_train',DESIGN])
def test_receipt_verified_with_cas_and_preserved_final_notice(tmp_path,monkeypatch,tool):
    rt,state,job=make_runtime(tmp_path,monkeypatch,tool)
    assert handoff.finish_current(rt,state,'train')
    assert len(rt.events)==1 and rt.events[0][0]=='worker_completed'
    state=rt.snapshot()
    assert state['status']=='completed'
    assert not rt.store.snapshot()['leases']
    assert not handoff.finish_current(rt,state,'train')
    notice={'kind':'job_completed','payload':{'job':job}}
    assert superseded_runtime_event(notice,state)
    payload=dict(rt.events[0][1],correlation_token='claim',attempt_id='attempt',plan_version=1)
    assert not superseded_runtime_event({'kind':'worker_completed','payload':payload},state)
    assert json.loads((rt.root/'recovery_state.json').read_text())['key']['status']=='completed'


@pytest.mark.parametrize('change',['paused','wrong_job','bad_model','bad_marker','dossier','gate','changed_plan','interrupted'])
def test_unverified_or_changed_node_never_skips_owner_review(change,tmp_path,monkeypatch):
    rt,state,job=make_runtime(tmp_path,monkeypatch,DESIGN if change=='bad_marker' else 'ml_train')
    node=state['nodes']['train']
    if change=='paused':state['user_paused']=True
    if change=='wrong_job':job['attempt_id']='old'
    if change=='bad_model':(rt.root/'output/model.json').write_text('{}')
    if change=='bad_marker':(rt.root/'output/job.done').write_text('999')
    if change=='dossier':node['validation_dossier']['verdict']='recover'
    if change=='gate':(rt.root/'recovery_state.json').write_text('{}')
    if change=='changed_plan':state['plan_version']=2
    if change=='interrupted':rt.main._interrupt_requested=lambda: True
    assert not handoff.finish_current(rt,state,'train')
    assert rt.snapshot()['nodes']['train']['status']=='prefinish'
    assert not rt.events


@pytest.mark.parametrize('change',['job','attempt','owner','status','decision','scope','paused','none'])
def test_retire_only_obsolete_placement_question(change,tmp_path,monkeypatch):
    rt,state,job=make_runtime(tmp_path,monkeypatch,DESIGN)
    params=dict(question='作业仍在排队，迁移还是等待？',related_nodes=['train'],
                recovery_key='',candidate_job_id='123',decision_id='q')
    if change=='job':params['candidate_job_id']='999'
    if change=='attempt':job['attempt_id']='stale'
    if change=='owner':job['username']='other'
    if change=='status':job['state']='PENDING'
    if change=='decision':params['question']='请确认是否修改压力？'
    if change=='scope':params['recovery_key']='key'
    if change=='paused':state['user_paused']=True
    rt.main._pending_user_interaction=dict(tool='user_decision',params=params)
    assert handoff.retire_queue_question(rt.main,state)==(change=='none')
    assert (rt.main._pending_user_interaction is None)==(change=='none')


def test_training_directory_sources_are_authenticated_and_fail_closed(tmp_path,monkeypatch):
    from agents.scientific_review import native_result_sources, referenced_native_steps
    from agents.answer_delivery import sources_unchanged,source_references
    rt,state,_=make_runtime(tmp_path,monkeypatch)
    assert handoff.finish_current(rt,state,'train')
    state = rt.snapshot()
    answer = 'Job 123 produced a validation MAE of 0.'
    assert set(referenced_native_steps(state,rt.root/'evidence',answer))=={'train'}
    sources = native_result_sources(state,rt.root/'evidence',answer)
    assert len(sources)==1
    facts = sources[0]['method_facts']['ml_training']
    assert facts['n_train']==6 and facts['n_valid']==2 and facts['test_ids_evaluated']==[]
    references=source_references({'payload':{'native_result_sources':sources}})
    assert len(references)==7 and sources_unchanged(references)
    (rt.root/'output/validation_predictions.csv').write_text('changed')
    assert not sources_unchanged(references)
    assert native_result_sources(state,rt.root/'evidence',answer)==[]


def test_existing_blocked_review_keeps_ownership(tmp_path,monkeypatch):
    rt,state,_=make_runtime(tmp_path,monkeypatch,DESIGN)
    state['scientific_owner_reviews']={'review':{'phase':'blocked','binding':{'token':'claim'}}}
    assert not handoff.finish_current(rt,state,'train')
    assert rt.snapshot()['nodes']['train']['status']=='prefinish'
