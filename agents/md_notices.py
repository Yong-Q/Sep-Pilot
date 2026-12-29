"""Idempotence for late MD review notices after verified publication."""
from .workflow_patch import execution_contract


def delivered_md_notice(event, runtime, delivery):
    """A reader of a previously delivered trajectory cannot complete new work.

    Restrict this to one accepted native MD run with optional read-only
    observers. The caller checks all cited file hashes and repeats this
    predicate against fresh workflow state before acknowledging the event.
    """
    from .answer_delivery import digest
    from .parallel_workflow import WorkflowStore
    if (event['kind'] not in ('worker_completed','supervisor_review')
            or event.get('main_chat') not in ('pending','retry') or event.get('supervisor') != 'delivered'
            or runtime.get('user_paused') or runtime['status'] != 'completed'
            or delivery['phase'] != 'published' or delivery['review_status'] != 'verified'
            or not delivery.get('runtime_completed') or delivery.get('source_gaps')
            or not delivery.get('review_receipt_sha256') or not delivery.get('publication_id')
            or delivery['publication_id'] != delivery['draft_id']):
        return False
    binding, = delivery['native_bindings']
    parent = binding['step_id']
    nodes = runtime['nodes']
    producer = nodes[parent]
    if producer['contract']['tool'] != 'run_md_optimize':
        return False
    p, decision = event['payload'], event['supervisor_receipt']
    goal = runtime['goal_contract']
    version = runtime['plan_version']
    workflow = WorkflowStore.identity(runtime['username'], runtime['conv_id'])
    step = p['step_id']
    node = nodes[step]
    if (digest(goal) != delivery['goal_sha256'] or goal['approved_plan_version'] != version
            or goal.get('execution_authorized') is not True
            or p['workflow_id'] != runtime['conv_id'] or p['runtime_id'] != workflow
            or p['plan_version'] != version or p['origin_goal_version'] != goal['version']
            or p['correlation_token'] != node['token'] or p['result_ref'] != node['result_ref']
            or p['evidence_call'] != node['evidence_call']
            or p.get('attempt_id') != node.get('attempt_id')
            or any(x.get(flag) for x in (p, decision) for flag in (
                'error','requires_user','observer_error','failure_recovery','patch','cancelled'))
            or decision['scientific_review']['passed'] is not True):
        return False
    facts = decision['authoritative_facts']
    job, = facts['jobs']
    dossier = producer['validation_dossier']
    md = dossier['method_facts']['md_native']
    job_ids = [job['job_id']]
    if (facts['runtime_status'] != 'completed' or facts['active_runtime_nodes']
            or facts['failed_recovery_keys'] or facts['unresolved_recovery_keys']
            or job['state']!='COMPLETED' or job['terminal'] is not True or job['failed'] is not False
            or not producer.get('jobs_confirmed_terminal') or not binding.get('attempt_id')
            or producer['attempt_id'] != binding['attempt_id'] or producer['token'] != binding['token']
            or any(x['job_ids'] != job_ids for x in (producer,binding,dossier))
            or dossier['verdict'] != 'pass' or md['ok'] is not True
            or dossier['workflow_id'] != workflow or dossier['step_id'] != parent
            or dossier['attempt_id'] != binding['attempt_id'] or dossier['plan_version'] != version
            or dossier['contract'] != producer['contract']
            or binding['dossier_call_id'] != dossier['evidence_call_id']
            or dossier['evidence_call_id'] not in producer['node_verification']['evidence_call_ids']):
        return False
    calls = decision['evidence_calls']
    if (not calls or any(c['tool']!='supervisor_decision' or c['agent']!='supervisor' or
            c['failed'] is not False for c in calls)
            or calls[-1]['params'] != {k:decision[k]for k in
            ('next_action','reason','evidence_refs','suggested_changes','scientific_review')}):
        return False
    for item in decision['suggested_changes']:
        if (not isinstance(item,dict) or set(item) not in ({'action'}, {'step_id','action'}, {'owner','instruction'})
                or item.get('step_id',step) not in nodes or item.get('owner','main_chat') != 'main_chat'):
            return False
    refs = set(decision['evidence_refs'])
    if not {producer['result_ref']['call_id'],dossier['evidence_call_id']} <= refs:
        return False
    sources = dict(delivery['sources'])
    artifacts = {item['path']:item['sha256'] for item in md['artifacts'].values()}
    if (not artifacts or dossier['evidence_path'] not in sources or len(sources)!=len(delivery['sources'])
            or any(not h or sources.get(f)!=h for f,h in artifacts.items())):
        return False
    approved = {n['step_id']:n for n in goal['approved_nodes']}
    if set(approved) != set(nodes) or len(approved)!=len(goal['approved_nodes']):
        return False
    for key, current in nodes.items():
        contract = current['contract']
        if (not current['token'] or current['status']!='succeeded' or current['phase']!='finish'
                or current.get('tool_returned') is not True or current['execution_plan_version']!=version
                or current['origin_goal_version']!=goal['version']
                or execution_contract(contract)!=execution_contract(approved[key])):
            return False
        if key != parent:
            # The full file, not the reader's (possibly truncated) preview,
            # is already bound to the published draft and rehashed by the API.
            if (contract['tool']!='read_file' or contract['depends_on'] != [parent]
                    or current.get('job_ids') or current.get('attempt_id') or current.get('artifacts')
                    or current['result'].get('error') or current['evidence_call']['failed'] is not False
                    or current['result']['path'] != contract['arguments']['path']
                    or current['result']['path'] not in artifacts):
                return False
    prefix = f"runtime:{workflow}:{node['token']}"
    if event['kind']=='worker_completed':
        return (event['event_id']==prefix+':succeeded' and decision['next_action']=='verified_complete'
                and {n['result_ref']['call_id'] for n in nodes.values()} <= refs)
    return (step==parent and event['event_id']==prefix+':prefinish:review'
            and p['parent_event_id']==prefix+':prefinish' and p['supervisor_decision']==decision
            and p['validation_dossier']['evidence_call_id']==dossier['evidence_call_id']
            and decision['next_action']=='advance_dependencies')
