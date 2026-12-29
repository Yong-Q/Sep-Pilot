"""Eligibility of already reviewed local GCMC exports for notice coalescing."""
import hashlib
import json

from .workflow_patch import execution_contract


def _same_call(node, tool):
    call, ref = node['evidence_call'], node['result_ref']
    args = node.get('effective_arguments') or node['contract']['arguments']
    return (call['failed'] is False and call['tool'] == tool and call['params'] == args
            and call['call_id'] == ref['call_id'] and call['evidence_path'] == ref['evidence_path']
            and hashlib.sha256(json.dumps(node['result'], ensure_ascii=False, default=str).encode()).hexdigest()
                == call['result_sha256'])


def _matches_csv_content(result, expected):
    # read_file can translate CRLF and omit the final newline. Reconstruct
    # only these encodings and require an exact byte hash of the original CSV.
    text = result['content']
    if (not isinstance(text, str) or not text or '\r' in text or len(text) > 2*1024**2
            or result['total_lines'] > result['limit'] or len(text.splitlines()) != result['total_lines']):
        return False
    for content in (text, text + '\n'):
        for eol in ('\n', '\r\n'):
            if hashlib.sha256(content.replace('\n', eol).encode()).hexdigest() == expected:
                return True
    return False


def linked_exports(nodes, producers, bindings, sources, goal):
    """Check the whole batch -> optional validation -> summary -> reader path.

    The caller checks the scheduler attempt/dossier, ownership and event tokens.
    The API rehashes the original bytes before acknowledging queued events.
    """
    if len(producers) != 1:
        return {}
    parent, = producers
    upstream = nodes[parent]
    if upstream['contract']['tool'] != 'run_gcmc_batch':
        return {}
    approved = {n['step_id']: n for n in goal['approved_nodes']}
    if len(approved) != len(goal['approved_nodes']) or set(approved) != set(nodes):
        return {}
    for step, node in nodes.items():
        tool = node['contract']['tool']
        if (node['phase'] != 'finish' or node['tool_returned'] is not True or not node['token']
                or node['execution_plan_version'] != goal['approved_plan_version']
                or node['origin_goal_version'] != goal['version']
                or execution_contract(node['contract']) != execution_contract(approved[step])
                or not _same_call(node, tool)):
            return {}
        if step != parent and (node.get('attempt_id') or node.get('job_ids') or node.get('recovery_key')):
            return {}
    summaries = [step for step in nodes if nodes[step]['contract']['tool']=='analyze_gcmc_screening']
    if len(summaries) != 1:
        return {}
    summary, = summaries
    if set(bindings) != {parent, summary}:
        return {}
    export, binding = nodes[summary], bindings[summary]
    args, result = export['contract']['arguments'], export['result']
    native = upstream['validation_dossier']['method_facts']['gcmc_native']
    if (binding['token'] != export['token'] or binding.get('attempt_id') or binding.get('job_ids')
            or binding.get('dossier_call_id') or export['result_ref']['evidence_path'] not in sources
            or upstream['result']['work_dir'] != native['root'] or args['work_dir'] != native['root']
            or upstream['job_ids'] != [upstream['result']['job_id']] or not native['cases']
            or native['all_cases_passed'] is not True or result['ok'] is not True
            or result['synthetic_data_used'] is not False or result.get('top_cif_dir')):
        return {}
    expected = {f['path']: {'bytes':f['size'], 'sha256':f['sha256']}
                for c in native['cases'] for f in (c['native_input'],c['data'])}
    outputs = result['output_facts']
    if (len(expected) != 2 * len(native['cases']) or expected != result['source_facts']
            or {args['output_csv'], args['output_markdown']} != set(outputs)
            or set(outputs) != set(export['artifacts'])
            or any(result[k] != args[k] for k in ('output_csv','output_markdown'))
            or any(sources.get(path) != fact['sha256']
                   for facts in (expected, outputs) for path, fact in facts.items())):
        return {}
    eligible = {summary: export}
    validated = set()
    for step, node in nodes.items():
        if step in bindings:
            continue
        contract = node['contract']
        params, observation = contract['arguments'], node['result']
        if node.get('artifacts') or node.get('effective_arguments') not in (None, params):
            return {}
        if contract['tool'] == 'validate_gcmc_results':
            if (contract['depends_on'] != [parent] or params != {'work_dir':native['root']}
                    or observation['validation_passed'] is not True or observation.get('issues')
                    or observation.get('warnings') or observation.get('status') != 'success'
                    or observation['total_pressure_points'] != len(native['cases'])):
                return {}
            validated.add(step)
        elif contract['tool'] == 'read_file':
            path = params['path']
            if (contract['depends_on'] != [summary] or path != args['output_csv']
                    or observation['path'] != path or observation.get('error')
                    or observation['offset'] != 0 or observation['truncated'] is not False
                    or not _matches_csv_content(observation, sources[path])):
                return {}
        else:
            return {}
        eligible[step] = node
    if set(export['contract']['depends_on']) != validated | {parent}:
        return {}
    return eligible


def completed_reader_reminder(event, nodes, producers, readers, sources):
    """A final supervisor decision can restate the same verified local export.

    A successful native job alone is insufficient. Require all original tool
    references, a complete CSV read, reviewed submission evidence and a final
    supervisor receipt with no pending work. The caller binds the entire
    receipt to the draft and rechecks it only after independent publication.
    """
    receipt = event.get('supervisor_receipt') or {}
    payload = event.get('payload') or {}
    step = payload.get('step_id')
    fields = {'next_action', 'reason', 'evidence_refs', 'suggested_changes'}
    if 'scientific_review' in receipt:
        review = receipt['scientific_review']
        if (not isinstance(review, dict) or set(review) != {'passed', 'issues'}
                or review['passed'] is not True or review['issues'] != []):
            return False
        fields.add('scientific_review')
    if (event.get('supervisor') != 'delivered' or event.get('main_chat') not in {'pending', 'retry'}
            or payload.get('runtime_completed') is not True
            or step not in readers or readers[step]['contract']['tool'] != 'read_file'
            or receipt.get('next_action') != 'verified_complete'
            or set(receipt) != fields | {'authoritative_facts', 'evidence_calls'}):
        return False
    parent, = producers
    producer = nodes[parent]
    requested = producer['result'].get('script')
    if not requested or requested not in sources or producer['result_ref']['evidence_path'] not in sources:
        return False
    facts = receipt['authoritative_facts']
    job, = facts['jobs']
    if (facts.get('runtime_status') != 'completed' or job.get('terminal') is not True
            or job.get('state') != 'COMPLETED' or job.get('failed') is not False
            or [job.get('job_id')] != producer['job_ids']
            or any(facts.get(k) != [] for k in ('active_runtime_nodes', 'failed_recovery_keys',
                                                  'unresolved_recovery_keys'))):
        return False
    refs = receipt['evidence_refs']
    expected = {node['evidence_call']['call_id'] for node in nodes.values()}
    if not isinstance(refs, list) or len(refs) != len(nodes) or set(refs) != expected:
        return False
    calls = receipt['evidence_calls']
    if not isinstance(calls, list) or not 1 <= len(calls) <= 16:
        return False
    # The supervisor may have explicitly read back the same CSV or a
    # producer receipt. Any new source, failed call or other action keeps
    # the notification live, even on a nominally complete job.
    for check in calls[:-1]:
        if (check.get('tool') != 'read_file' or check.get('agent') != 'supervisor'
                or check.get('failed') is not False or not check.get('call_id')
                or check['params']['path'] not in sources):
            return False
    decision = calls[-1]
    if (decision.get('agent') != 'supervisor' or decision.get('tool') != 'supervisor_decision'
            or decision.get('failed') is not False or not decision.get('call_id')
            or decision.get('params') != {k: receipt[k] for k in fields}):
        return False
    changes = receipt['suggested_changes']
    return (isinstance(changes, list) and 0 < len(changes) <= len(nodes)
            and all(isinstance(item, dict) and set(item) <= {'step_id', 'action'}
                    and item.get('step_id', step) in nodes
                    and isinstance(item.get('action'), str) and item['action'].strip()
                    for item in changes))
