"""Technical completion of native ML jobs. No physical or scientific endorsement."""
from pathlib import Path
import csv
import io
import json
import math
import re

from .membrane import ADAPTERS, check_job
from .ml_dataset import owner, read_owned, read_version, training_signature
from .recovery import RecoveryGate, result_object
from .workflow_patch import execution_contract

TOOLS = frozenset(ADAPTERS) | {'ml_train'}
INVALID = (ValueError, TypeError, KeyError, IndexError, OSError, ArithmeticError, AttributeError)


def _approved(main, state, node):
    goal = main.goal_contract.to_dict()
    contract = node['contract']
    approved = [c for c in goal['approved_nodes'] if c['step_id'] == contract['step_id']]
    return (state['status'] in {'active', 'completed'} and not state.get('user_paused')
            and not state.get('pause_kind') and not getattr(main, '_pending_workflow_patch', None)
            and not getattr(main, '_awaiting_plan_approval', False)
            and state['goal_contract'] == goal and goal['execution_authorized'] is True
            and goal['execution_mode'] == 'workflow' and node['origin_goal_version'] == goal['version']
            and node['execution_plan_version'] == state['plan_version'] == goal['approved_plan_version']
            and contract['tool'] in TOOLS and len(approved) == 1
            and execution_contract(contract) == execution_contract(approved[0]))


def _completed(job, state, node):
    jid, = node['job_ids']
    work = result_object(node['result'])['work_dir']
    if not (jid.isdecimal() and node['attempt_id'] and node['recovery_key']
            and job['recovery_key'] == node['recovery_key'] and job['failed'] is False
            and job['terminal'] is True and not job.get('cancel_request')):
        raise ValueError('Unconfirmed terminal job')
    check_job(job, dict(owner={k: state[k] for k in ('username','conv_id')}, job_id=jid,
                        tool=node['contract']['tool'], attempt_id=node['attempt_id']), work)


def completed_queue_job(main, state, params):
    """Only a placement choice for one already completed, positively identified job."""
    try:
        jid = str(params.get('candidate_job_id') or '')
        if not jid.isdecimal() or params.get('recovery_key') or params.get('withdrawn_reconsideration'):
            return False
        step, = params['related_nodes']
        node = state['nodes'][step]
        if (node['status'] not in {'waiting_jobs','prefinish','succeeded'}
                or node['job_ids'] != [jid] or not _approved(main, state, node)):
            return False
        # Never treat a scientific choice, job reconciliation or a resubmit
        # decision as consent just because the question cites a scheduler ID.
        text = params['question']
        if (not re.search(r'排队|队列|pending|queued?', text, re.I)
                or not re.search(r'迁移|调度|节点|分区|等待|retarget|migrate|partition|node|wait', text, re.I)
                or re.search(r'重算|重跑|重交|重新提交|重新训练|取消|撤销|rerun|resubmit|cancel',text,re.I)):
            return False
        job, = [j for j in main._chain_jobs() if str(j.get('job_id')) == jid]
        _completed(job, state, node)
        return True
    except INVALID:
        return False


def retire_queue_question(main, state):
    pending = getattr(main, '_pending_user_interaction', None) or {}
    if pending.get('tool') != 'user_decision':
        return False
    params = pending.get('params') or {}
    if not completed_queue_job(main, state, params) or main._pending_user_interaction is not pending:
        return False
    main.context['invalidated_user_decision'] = {
        'kind': 'completed_job_placement',
        'decision_id': params.get('decision_id'), 'step_id': params['related_nodes'][0],
        'job_id': params['candidate_job_id'], 'reason': 'original job completed before placement decision'}
    main._pending_user_interaction = None
    main._waiting_for_user_input = False
    main._checkpoint('obsolete_completed_job_placement')
    return True


def _training_facts(runtime, node, *, recheck):
    """Validate immutable request, split membership, model and validation scores."""
    from .ml_runtime import MLRuntime
    from .ml_tool_adapter import _find
    root = runtime.root
    rt = MLRuntime(root, Path(runtime.main.config.project_root)/'data/state/native_ml_loops.json',
                   watch=runtime.job_watch)
    attempt = _find(rt, {'job_id':node['job_ids'][0]}, 'train')
    record = rt.snapshot()['jobs'][attempt]
    if (attempt != node['attempt_id'] or record['recovery_key'] != node['recovery_key']
            or record['submission'] != result_object(node['result'])):
        raise ValueError('ML receipt differs from the bound attempt')
    work = Path(record['work_dir'])
    args = node['contract']['arguments']
    request, request_fact = read_owned(root, work/'request.json')
    request = json.loads(request)
    kind = args.get('model_type','GBR').upper()
    if (request_fact['sha256'] != record['request']['sha256'] or request['model_type'] != kind
            or request['dataset'] != record['dataset'] or request['action'] != 'train'
            or request['owner'] != owner(root) or request['attempt_id'] != attempt
            or request['recovery_key'] != node['recovery_key'] or request['work_dir'] != str(work)
            or args.get('output_dir', str(work)) != str(work)):
        raise ValueError('ML request does not match the approved training node')
    data = read_version(root, record['dataset']['path'], record['dataset']['sha256'])
    receipt = rt.collect(attempt, check_only=True)
    result = receipt['result']
    outputs = result['artifacts']
    paths = {'model':'model.json', 'metadata':'model_metadata.json',
             'feature_importance':'feature_importance.csv', 'validation_predictions':'validation_predictions.csv'}
    if any(outputs[key]['path'] != str(work/name) for key,name in paths.items()):
        raise ValueError('Incomplete native training artifact set')
    meta = json.loads(read_owned(root,work/'model_metadata.json')[0])
    model = json.loads(read_owned(root,work/'model.json',limit=32*1024*1024)[0])
    facts = result['facts']
    train, valid = [[k for k in data['split'][part] if k in data['labels']] for part in ('train','valid')]
    if (not valid or len(train)<4 or facts['train_ids'] != train or facts['valid_ids'] != valid
            or model['format'] != 'native-'+kind.lower()+'-json-v1'
            or model['format'] != meta['model_format']
            or any(key in args and args[key] != data[field]
                   for key,field in (('target','target'),('target_unit','unit'),('features','features')))

            or facts['n_train']!=len(train) or facts['n_valid']!=len(valid)
            or facts['n_test']!=len(data['split']['test']) or facts['test_ids_evaluated'] != []
            or facts['test_labels_used_for_training_or_acquisition'] is not False
            or facts['model_type'] != kind or meta['status'] != 'success'
            or meta['scientific_acceptance'] is not False or result['scientific_acceptance'] is not False
            or meta['model_sha256'] != outputs['model']['sha256']
            or meta['dataset_version'] != record['dataset']['sha256']
            or model['dataset_version'] != meta['dataset_version']
            or model['training_signature'] != training_signature(data)
            or meta['features_used'] != data['features'] or model['features'] != data['features']
            or model['target'] != data['target'] or meta['target'] != data['target']
            or model['unit'] != data['unit'] or meta['target_unit'] != data['unit']
            or any(meta[k]!=v for k,v in facts.items() if k!='test_metrics_status')
            or any(not math.isfinite(facts[k]) or facts[k]<0 for k in ('valid_mae','valid_rmse'))):
        raise ValueError('Inconsistent training metadata or partition')
    # Validate only held-out validation rows, never load a pickled estimator or
    # inspect test outcomes. Avoid rerunning fitted models in the web process.
    raw, fact = read_owned(root, work/'validation_predictions.csv')
    rows = list(csv.DictReader(io.StringIO(raw.decode('utf8'))))
    if (fact['sha256'] != outputs['validation_predictions']['sha256']
            or [row['sample_id'] for row in rows] != valid
            or any(row['split'] != 'VALID' or float(row['observed']) != data['labels'][row['sample_id']]['value']
                   for row in rows)):
        raise ValueError('Validation rows do not match the revealed validation split')
    errors = [float(row['predicted']) - float(row['observed']) for row in rows]
    if (not math.isclose(sum(map(abs, errors))/len(valid), facts['valid_mae'], abs_tol=1e-10)
            or not math.isclose(math.sqrt(sum(v*v for v in errors)/len(valid)), facts['valid_rmse'], abs_tol=1e-10)):
        raise ValueError('Reported validation errors disagree with the native predictions')
    if not recheck:
        adopted = rt.collect(attempt)
        if adopted['result'] != result or adopted['result_source'] != receipt['result_source']:
            raise ValueError('Training result changed during adoption')
    elif record['status'] != 'verified' or record['result_source'] != receipt['result_source']:
        raise ValueError('Training verification was superseded')
    return {'model_type':kind,'target':data['target'],'unit':data['unit'],
            'dataset_version':meta['dataset_version'],'model_sha256':meta['model_sha256'],
            'result_sha256':receipt['result_source']['sha256'],'scientific_acceptance':False,
            **{k:facts[k] for k in ('n_train','n_valid','n_test','valid_mae','valid_rmse')}}


def _proof(runtime, state, step, *, recheck=False):
    node = state['nodes'][step]
    jid, = node['job_ids']
    job = runtime.job_watch.get(jid)
    _completed(job, state, node)
    ledger = RecoveryGate(path=runtime.root/'recovery_state.json').snapshot()[node['recovery_key']]
    if (ledger['status'] != 'completed_unverified' or ledger['attempt_id'] != node['attempt_id']
            or ledger['job_ids'] != [jid] or ledger['tool'] != node['contract']['tool']):
        raise ValueError('Stale native recovery receipt')
    if node['contract']['tool'] in ADAPTERS:
        from .membrane_results import inspect
        return inspect(runtime, state, step, {'ledger':ledger,'jobs':{jid:job}})['provenance_sha256']
    ref = node['result_ref']
    call = json.loads(read_owned(runtime.root,runtime.root/'evidence'/(ref['call_id']+'.json'))[0])
    if (call['call_id']!=ref['call_id'] or call['tool']!='ml_train' or call['failed'] is not False
            or call['params']!=(node.get('effective_arguments') or node['contract']['arguments'])
            or result_object(call['result'])!=result_object(node['result'])):
        raise ValueError('Training evidence changed')
    return _training_facts(runtime,node,recheck=recheck)


def finish_current(runtime, state, step):
    """Return False on incomplete proof so normal owner review remains available."""
    from .workflow_user_control import workflow_control_guard
    main = runtime.main
    try:
        node = state['nodes'][step]
        dossier = node['validation_dossier']
        if (node['status']!='prefinish' or not node.get('token') or not runtime.job_watch
                or state['status']!='active' or not _approved(main,state,node)
                or main._pending_user_interaction or node['machine_output_check'] is not True
                or node['jobs_confirmed_terminal'] is not True or node['tool_returned'] is not True
                or dossier['verdict']!='pass' or dossier['inventory'].get('truncated') is not False
                or dossier['inventory'].get('escaped_paths') or not dossier['evidence_call_id']
                or node['contract'].get('agent')!='analyst'
                or (state['username'],state['conv_id'])!=(runtime.username,runtime.conv_id)):
            return False
        guard = workflow_control_guard(main,runtime.username,runtime.conv_id)
        if not guard():return False
        if node['contract']['step_id'] != step or not node['contract'].get('expected_outputs'):
            return False
        # Existing reviews, including negative decisions, retain ownership.
        if any((item.get('binding') or {}).get('token') == node['token']
               for item in (state.get('scientific_owner_reviews') or {}).values()):
            return False
        proof = _proof(runtime,state,step)
        def valid():
            return (guard() and runtime.main is main and not main._pending_user_interaction
                    and not main._pending_workflow_patch and main.goal_contract.to_dict()==state['goal_contract'])
        def recheck():
            return valid() and _proof(runtime,state,step,recheck=True)==proof
        if not valid():return False
        result = runtime.finish_node(step,[dossier['evidence_call_id']],
            'Native scheduler, attempt, request and output artifacts verified. Scientific interpretation remains pending.',
            control_valid=valid, review_valid=recheck, native_receipt=proof)
        return result.get('ok') is True
    except INVALID:
        return False


def redundant_notice(event, state):
    """Suppress stale notifications only. Never drop the final worker event."""
    if not state or state.get('status') not in {'completed', 'active'} or state.get('user_paused'):
        return False
    payload = event.get('payload') or {}
    if payload.get('requires_user') or event.get('kind') not in {'worker_completed','job_completed'}:
        return False
    if state.get('plan_version') != (state.get('goal_contract') or {}).get('approved_plan_version'):
        return False
    for step,node in state.get('nodes', {}).items():
        receipt = (node.get('node_verification') or {}).get('native_receipt')
        if not receipt or node.get('status') != 'succeeded' or not node.get('jobs_confirmed_terminal'):
            continue
        if (node.get('contract',{}).get('tool') not in TOOLS or not node.get('attempt_id')
                or not node.get('token') or node.get('execution_plan_version') != state['plan_version']):
            continue
        if event['kind']=='job_completed':
            try:
                _completed(payload['job'], state, node)
            except INVALID:
                continue
            return True
        if (payload.get('step_id')==step and payload.get('attempt_id')==node['attempt_id']
                and payload.get('correlation_token')==node['token']
                and payload.get('plan_version')==state['plan_version']
                and payload.get('runtime_completed') is False
                and (state.get('status') == 'completed'
                     or any(other.get('status') in {'pending','running','waiting_jobs','prefinish'}
                            for other in state['nodes'].values()))):
            return True
    return False


def training_review_facts(root, node):
    """Bind an answer to the exact training files even for directory contracts."""
    proof = node['node_verification']['native_receipt']
    if (node['status'] != 'succeeded' or not isinstance(proof, dict)
            or proof.get('scientific_acceptance') is not False
            or node['validation_dossier']['evidence_call_id'] not in node['node_verification']['evidence_call_ids']):
        raise ValueError('Missing verified ML receipt')
    receipt = result_object(node['result'])
    work = Path(receipt['work_dir'])
    raw, source = read_owned(root, work/'worker_result.json')
    result = json.loads(raw)
    if (source['sha256'] != proof['result_sha256'] or result['action'] != 'train'
            or result['owner'] != owner(root) or result['attempt_id'] != node['attempt_id']
            or [result['job_id']] != node['job_ids'] or result['status'] != 'completed'
            or result['request_sha256'] != receipt['request']['sha256']
            or result['dataset_version'] != proof['dataset_version']
            or result['artifacts']['model']['sha256'] != proof['model_sha256']):
        raise ValueError('ML training receipt changed since technical verification')
    sources = [source]
    for item in [receipt['request'], *result['artifacts'].values()]:
        path = Path(item['path'])
        if path.parent != work:
            raise ValueError('ML evidence outside verified output directory')
        _, observed = read_owned(root, path, limit=32*1024*1024)
        if observed['sha256'] != item['sha256']:
            raise ValueError('ML source changed since technical verification')
        sources.append(observed)
    facts = result['facts']
    expected = {k:facts[k] for k in ('model_type','valid_mae','valid_rmse','n_train','n_valid','n_test')}
    if any(proof[key] != value for key,value in expected.items()):
        raise ValueError('Training facts do not match the technical receipt')
    return {**proof, 'sources':sources,
            'test_ids_evaluated':facts['test_ids_evaluated'],
            'validation_ids':facts['valid_ids'][:100],
            'train_ids':facts['train_ids'][:100],
            'feature_importance':facts['feature_importance'][:32],
            **{key:facts[key] for key in ('training_mean','baseline_valid_mae','baseline_valid_rmse',
               'synthetic_fixture','cv_folds','cv_mae_mean',
               'cv_rmse_mean','cv_r2_mean','label_source_kind','feature_importance_interpretation',
               'test_labels_used_for_training_or_acquisition') if key in facts}}
