"""Match late supervisor notifications to already delivered local exports."""


def delivered_export_notice(event, runtime, delivery):
    from .answer_delivery import _delivered_sandbox, digest
    from .parallel_workflow import WorkflowStore
    payload = event['payload']
    decision = payload['supervisor_decision']
    facts = decision['authoritative_facts']
    parent = payload['parent_event_id']
    version = runtime['plan_version']
    workflow = WorkflowStore.identity(runtime['username'], runtime['conv_id'])
    if (event['kind'] != 'supervisor_review' or event['event_id'] != parent + ':review'
            or event.get('supervisor_receipt') != decision or event['supervisor'] != 'delivered'
            or event['main_chat'] not in ('pending', 'retry')
            or decision.get('next_action') != 'verified_complete'
            or any(obj.get(key) for obj in (decision, payload) for key in (
                'requires_user', 'scientific_review', 'error', 'failure_recovery', 'observer_error', 'patch'))
            or payload['runtime_id'] != workflow or payload['workflow_id'] != runtime['conv_id']
            or payload['plan_version'] != version or payload['origin_goal_version'] != runtime['goal_contract']['version']
            or facts['runtime_status'] != 'completed' or facts['active_runtime_nodes']
            or facts['failed_recovery_keys'] or facts['unresolved_recovery_keys']
            or digest(runtime['goal_contract']) != delivery['goal_sha256']
            or runtime.get('user_paused') or not runtime['goal_contract']['execution_authorized']):
        return False
    nodes = runtime['nodes']
    bindings = {b['step_id']: b for b in delivery['native_bindings']}
    if len(bindings) != len(delivery['native_bindings']) or set(nodes) != set(bindings):
        return False
    step, = [k for k, n in nodes.items() if n['contract']['tool'] == 'run_analysis_sandbox']
    node = nodes[step]
    if not node['result'].get('table_checks') or not all(
            check.get('ok') is True for check in node['result']['table_checks']):
        return False
    if any(set(item) != {'step_id','action'} or item['step_id'] != step
           or not isinstance(item['action'], str) for item in decision['suggested_changes']):
        return False
    refs = set(decision['evidence_refs'])
    jobs = set()
    for key, current in nodes.items():
        b = bindings[key]
        if (current['status'] != 'succeeded' or current['token'] != b['token']
                or current['result_ref']['call_id'] not in refs
                or current.get('attempt_id') != b.get('attempt_id')
                or current.get('job_ids', []) != b['job_ids']):
            return False
        if key != step:
            dossier = current['validation_dossier']
            if (not b.get('attempt_id') or not b.get('job_ids')
                    or dossier['verdict'] != 'pass' or dossier['evidence_call_id'] != b['dossier_call_id']
                    or not current['jobs_confirmed_terminal'] or key not in node['contract']['depends_on']):
                return False
            jobs.update(map(str,b['job_ids']))
    # The causal event is bound by its canonical ID above. A supervisor
    # may cite only the actual tool calls, without citing the event itself.
    if (not jobs or {str(j['job_id']) for j in facts['jobs']} != jobs
            or any(j['state'] != 'COMPLETED' or j['terminal'] is not True or j['failed'] is not False
                   for j in facts['jobs'])):
        return False
    expected = f"runtime:{workflow}:{node['token']}:succeeded"
    if parent == f'runtime:{workflow}:start:{version}':
        # Validate the same producer proof as a completed worker notification.
        details = dict(step_id=step, correlation_token=node['token'], runtime_id=workflow,
                       plan_version=version, runtime_completed=True,
                       origin_goal_version=node['origin_goal_version'], result_ref=node['result_ref'],
                       evidence_call=node['evidence_call'])
    elif parent == expected and payload['step_id'] == step:
        details = payload
    else:
        return False
    return _delivered_sandbox(dict(event_id=expected, payload=details),runtime,delivery,bindings[step],node)
