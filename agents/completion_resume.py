"""Resume only a final result notice from the exact interrupted execution."""
from .answer_delivery import digest, source_references, sources_unchanged
from .workflow_reply_facts import current_task_status
from .workflow_patch import execution_contract


def pending_completion(event, state, session, username, conv_id):
    """No dispatch authority. Retain one exact final event for ordinary review."""
    from .parallel_workflow import WorkflowStore
    from .scientific_review import native_result_sources
    if (event.get('kind') != 'worker_completed' or event.get('main_chat') not in ('pending','retry')
            or event.get('supervisor') == 'obsolete' or state.get('status') != 'completed'
            or state.get('user_paused') or getattr(session,'task_complete',True) is not False
            or getattr(session,'_pending_workflow_patch',None) or getattr(session,'_waiting_for_user_input',False)
            or getattr(session,'_pending_user_interaction',None) or getattr(session,'_awaiting_plan_approval',False)):
        return False
    try:
        payload = event['payload']
        delivery = session.context['answer_delivery']
        previous = delivery['workflow_status']
        goal = session.goal_contract.to_dict()
        root = session._evidence_root
        workflow = WorkflowStore.identity(username, conv_id)
        version, step = state['plan_version'], payload['step_id']
        node = state['nodes'][step]
        old, = previous['incomplete_nodes']
        token = node['token']
        expected = f'runtime:{workflow}:{token}:succeeded'
        saved = state['outbox'][expected]
        if (not token or delivery['phase'] != 'published' or delivery['review_status'] != 'not_required'
                or previous.get('complete') is not False or previous.get('user_paused')
                or previous.get('omitted_nodes') or previous['workflow_status'] != 'active'
                or delivery['workflow_status_sha256'] != digest(previous)
                or previous['scope'] != dict(username=username,conv_id=conv_id)
                or previous['workflow_id'] != workflow or previous['goal_version'] != goal['version']
                or previous['plan_version'] != version or state['goal_contract'] != goal
                or goal['execution_authorized'] is not True
                or old['step_id'] != step or old['token'] != token or old.get('attempt_id') != node.get('attempt_id')
                or old.get('job_ids') != node.get('job_ids') or old['status'] not in ('running','prefinish','waiting_jobs')
                or event['event_id'] != expected or saved['event_id'] != expected
                or saved['kind'] != event['kind'] or saved['sent'] is not True or saved['payload'] != payload
                or payload['runtime_completed'] is not True or payload['runtime_id'] != workflow
                or payload['workflow_id'] != conv_id or payload['plan_version'] != version
                or payload['origin_goal_version'] != goal['version'] or node['origin_goal_version'] != goal['version']
                or node['execution_plan_version'] != version or node['phase'] != 'finish'
                or node['tool_returned'] is not True or payload['correlation_token'] != token
                or payload.get('attempt_id') != node.get('attempt_id') or payload.get('error')
                or payload.get('requires_user') or payload.get('failure_recovery')
                or payload['result_ref'] != node['result_ref'] or payload['evidence_call'] != node['evidence_call']
                or node['evidence_call']['failed'] is not False):
            return False
        approved = {n['step_id']: n for n in goal['approved_nodes']}
        if (set(approved) != set(state['nodes']) or any(
                n['status'] != 'succeeded' or execution_contract(n['contract']) != execution_contract(approved[k])
                for k,n in state['nodes'].items())):
            return False
        current = current_task_status(state, username=username, conv_id=conv_id, goal=goal, evidence_root=root)
        if not current or not current['complete']:
            return False
        source, = native_result_sources(state, root, selected_steps={step})
        references = source_references(dict(payload=dict(native_result_sources=[source])))
        return bool(source.get('step_id') == step and references and sources_unchanged(references))
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, OSError, RecursionError):
        return False
