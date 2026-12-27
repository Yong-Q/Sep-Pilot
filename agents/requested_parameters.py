"""Recognize only typed parameter edits already fixed by the user goal.

This is an authorization comparison, not a text classifier or a second planner.
The normal compiler, output contracts, running-job leases and goal guards remain
responsible for validating and applying a complete candidate DAG.
"""
import copy
import re

from .workflow_patch import operational_patch


def proposal_goal_scope(goal):
    """Typed authority and approved graph, independent of conversation wording."""
    from .workflow_patch import execution_contract
    data=goal.to_dict()
    return {**{key:copy.deepcopy(data.get(key)) for key in (
        'method','gases','parameters','execution_mode','execution_authorized','approved_plan_version')},
        'approved_contracts':[execution_contract(node) for node in data.get('approved_nodes',[])]}


def rebase_confirmed_proposal(patch, goal):
    """Bind an authenticated apply to the same typed scope after a text revision.

    This function grants no approval. Session first checks the executing user,
    then the normal graph, scope, resource and runtime validators still run.
    Legacy proposals without a captured scope cannot be cross-version rebased.
    """
    result=copy.deepcopy(patch)
    version=result.get('goal_version',goal.version)
    if type(version) is not int or type(goal.version) is not int or version>goal.version:
        raise ValueError('user goal changed after this proposal; recompile against current constraints')
    if version==goal.version:
        return result
    if (result.get('goal_scope')!=proposal_goal_scope(goal)
            or result.get('base_version')!=goal.approved_plan_version):
        raise ValueError('user goal changed after this proposal; recompile against current constraints')
    result['goal_revision_rebase']={'from_version':result['goal_version'],'to_version':goal.version,
        'basis':'authenticated controller applied unchanged typed scope and approved base graph'}
    result['goal_version']=goal.version
    return result


def parameter_reconciliation(goal, runtime=None):
    """Show typed goal/plan differences to the planner without changing state."""
    from .goal_contract import _TOOL_METHOD
    runtime = runtime or {}
    differences = []
    for node in goal.approved_nodes:
        tool, arguments = node.get('tool'), node.get('arguments') or {}
        bindings = {}
        if _TOOL_METHOD.get(tool) in {'GCMC', 'HENRY'}:
            bindings['cycles'] = 'cycles'
        if 'temperature' in arguments:
            bindings['temperature'] = 'temperature_K'
        if tool == 'generate_structure':
            bindings.update(n_structures='n_structures', max_atoms='max_atoms')
        for argument, field in bindings.items():
            expected = goal.parameters.get(field)
            if expected is None or arguments.get(argument) == expected:
                continue
            state = runtime.get('nodes', {}).get(node['step_id'], {})
            differences.append({'step_id': node['step_id'], 'tool': tool, 'argument': argument,
                                'planned_value': copy.deepcopy(arguments.get(argument)),
                                'current_user_constraint': copy.deepcopy(expected),
                                'status': state.get('status', node.get('status', 'pending')),
                                'job_ids': copy.deepcopy(state.get('job_ids', []))})
    if not differences:
        return None
    return {'goal_version': goal.version, 'approved_plan_version': goal.approved_plan_version,
            'status': 'goal_plan_mismatch', 'applied': False, 'differences': differences}


def _requested_seed_reduction(message, before, existing_steps):
    """Bind an unambiguous reduction to the only pending inventory consumer.

    This affects a specific downstream step, not the inventory or other jobs.
    Never infer a target from an earlier instruction or an assistant message.
    """
    from .membrane import DESIGN
    if (not isinstance(message, str) or not message or before.get('tool') != DESIGN or not (before.get('arguments') or {}).get('input_path')
            or not before['arguments'].get('edit') or before['arguments'].get('list_seeds')
            or sum(n.get('tool') == DESIGN and bool((n.get('arguments') or {}).get('input_path'))
                   for n in existing_steps) != 1):
        return None
    if re.search(r'不(?:要|准|许|应|可|能|用)|禁止|别|能否|是否|如果|假设|或者|还是|'
                 r'先等|暂停|等待|确认后|[?？“”"\x60]|\b(?:not|if|or|could|would|wait|pause)\b', message, re.I):
        return None
    patterns = (
        r'(?:只取|仅取|只选|仅选|只用|仅用|减少到|减至|改为|改成|调整为)\s*([1-9]|10|[一二两三四五六七八九十])\s*个?种子',
        r'\b(?:use only|select only)\s+(10|[1-9])\s*seeds?\b',
        r'\breduce(?: the)? seed count to\s+(10|[1-9])(?=\s*[,.;]|$)',
    )
    matches = [value for pattern in patterns for value in re.findall(pattern, message, re.I)]
    if len(matches) != 1 or not re.search(
            r'直接(?:继续|执行|推进)|立即(?:执行|继续)|\b(?:proceed|continue|execute)\s+(?:now|directly)\b',
            message, re.I):
        return None
    raw = matches[0].replace('两', '二')
    target = int(raw) if raw.isdigit() else '一二三四五六七八九十'.index(raw) + 1
    prior = before['arguments'].get('seed_count', 1)
    if type(prior) != int or not 1 <= target < prior:
        return None
    return target


def requested_parameter_patch(existing_steps, changes, goal, project_root=None, *, current_message=None):
    old = {node['step_id']: node for node in existing_steps}
    reset = copy.deepcopy(changes)
    proof = []
    for change in reset:
        before = old.get(change.get('step_id'))
        after = change.get('node', {})
        if change.get('operation') != 'upsert' or not before or before.get('tool') != after.get('tool'):
            return None
        if (before.get('done') or before.get('job_ids')
                or before.get('status') in {'completed', 'succeeded', 'running', 'submitted',
                                           'waiting_jobs', 'uncertain', 'prefinish'}):
            return None
        # A parameter instruction does not authorize replacing the node owner,
        # data-flow edges, input provenance or resource-lock semantics.
        for field, default in (('agent', None), ('depends_on', []),
                               ('resource_locks', []), ('input_bindings', {})):
            if before.get(field, default) != after.get(field, default):
                return None
        prior_args, args = before.get('arguments', {}), after.get('arguments', {})
        for argument in set(prior_args) | set(args):
            if prior_args.get(argument) == args.get(argument):
                continue
            if argument == 'script' and after.get('tool') == 'run_analysis_sandbox':
                from .csv_export_edit import csv_edit_proof
                if len(changes) != 1 or change['step_id'] != after.get('step_id'):
                    return None
                edit = csv_edit_proof(before, after, existing_steps, goal, current_message)
                if not edit:
                    return None
                proof.append(edit)
                args[argument] = prior_args[argument]
                continue
            field = None
            if argument == 'cycles' and after.get('tool') in {'run_gcmc_batch', 'run_gcmc_isotherm'}:
                field = 'cycles'
            elif argument == 'temperature':
                field = 'temperature_K'
            elif argument in {'n_structures', 'max_atoms'} and after.get('tool') == 'generate_structure':
                field = argument
            elif argument == 'seed_count' and after.get('tool') == 'ml_membrane_design':
                field = argument
            if field is None:
                continue  # The remaining edit must pass the operational check.
            expected = goal.parameters.get(field)
            if field == 'seed_count':
                from .workflow_patch import execution_contract
                if not goal.execution_authorized:
                    return None
                # A planner can repeat the complete downstream graph to update
                # descriptions. Count executable deltas, not the number of rows.
                for other in changes:
                    if other.get('step_id') == change['step_id']:
                        continue
                    prior = old.get(other.get('step_id'))
                    if (not prior or other.get('operation') != 'upsert'
                            or execution_contract(prior) != execution_contract(other.get('node') or {})):
                        return None
                expected = _requested_seed_reduction(current_message, before, existing_steps)
            if expected is None or isinstance(expected, (list, dict, bool)) or args.get(argument) != expected:
                return None
            if field in {'cycles', 'n_structures', 'max_atoms', 'seed_count'} and (
                    type(args.get(argument)) is not int or args[argument] <= 0):
                return None
            proof.append({'step_id': change['step_id'], 'argument': argument,
                          'before': copy.deepcopy(prior_args.get(argument)),
                          'after': copy.deepcopy(args[argument]), 'goal_field': field})
            if argument in prior_args:
                args[argument] = copy.deepcopy(prior_args[argument])
            else:
                args.pop(argument, None)
    if not proof or not operational_patch(existing_steps, reset, project_root):
        return None
    return {'goal_version': goal.version, 'changes': sorted(proof, key=lambda item: (item['step_id'], item['argument']))}
