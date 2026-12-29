"""Declared path semantics for automatic dependency receipt bindings.

A collection root defines a hierarchy, not a single producer's child. More
interfaces may declare this policy without changing any workflow/node identity.
"""
from pathlib import Path
import re


CONTAINER_INPUTS = {
    'analyze_gcmc_screening': frozenset({'work_dir'}),
}


def sandbox_input_descriptor(arguments, target):
    """Resolve only the declared path slot of a pre-existing input descriptor."""
    match = re.fullmatch(r'input_files\.(0|[1-9][0-9]{0,5})\.path', target)
    sources = arguments.get('input_files')
    if not match or not isinstance(sources, list) or int(match[1]) >= len(sources):
        raise ValueError('missing or invalid sandbox input slot')
    source = sources[int(match[1])]
    if not isinstance(source, dict) or target in arguments:
        raise ValueError('ambiguous sandbox input slot')
    return source


def may_refine_to_child(tool, parameter):
    return parameter not in CONTAINER_INPUTS.get(tool, frozenset())


def required_path_inputs(tool, arguments):
    """Conditional required paths complement the registry's static required list."""
    from .membrane import DESIGN

    if (tool == DESIGN and arguments.get("edit") and not arguments.get("list_seeds")
            and not arguments.get("seed")):
        return {"input_path"}
    return set()


def artifact_issue(tool, target, arguments, producer, path):
    """Check file semantics that the generic file/directory contract cannot express."""
    from .membrane import ADAPTERS, DESIGN, LIMITS, RESULT, SURROGATE

    if target == "data_csv" and path.suffix.lower() != ".csv":
        return "Select a CSV table."
    if target in {"cif", "cif_path"} and path.suffix.lower() != ".cif":
        return "Select a CIF structure."
    if target != "input_path" or tool not in ADAPTERS:
        return None
    needs_edit = tool == SURROGATE and bool(set(LIMITS) & arguments.keys())
    if tool != DESIGN and not needs_edit and path.suffix.lower() == ".cif":
        return None
    if producer.get("tool") != DESIGN or path.name != RESULT:
        return "Select an upstream design result, or a CIF for inference without retention gates."
    source = producer.get("arguments") or {}
    if tool == DESIGN:
        if not source.get("list_seeds"):
            return "Bind the edit to a design inventory with list_seeds=true."
        if source.get("edit") and arguments.get("edit") != source["edit"]:
            return "Select an inventory filtered for the same edit as its consumer."
        rank = arguments.get("seed_rank", 1)
        count = arguments.get("seed_count", 1)
        available = source.get("top_k", 3)
        if all(type(n) is int for n in (rank, count, available)) and rank + count - 1 > available:
            return "Requested seed ranks exceed the inventory top_k. Increase inventory top_k or select fewer seeds."
        per_seed = arguments.get("top_k", 1)
        if type(count) is int and type(per_seed) is int and count * per_seed > 20:
            return "Reduce seed_count or per-seed top_k to at most 20 total edits."
    elif source.get("list_seeds"):
        return "Build candidate structures from the inventory before model inference."
    elif needs_edit and not source.get("edit"):
        return "Retention gates require a fresh edit with parent metrics."
    return None


def bind_inventory_filters(changes, existing_steps, conversation_root):
    """Propagate the required operation into new, single-purpose inventories.

    Never change an existing inventory or resolve conflicting consumer edits by
    picking one arbitrarily. A persisted unfiltered list may still contain the
    explicitly selected compatible seed, checked at dispatch.
    """
    from .membrane import DESIGN, EDIT, RESULT
    from .output_contract import output_path
    from .workflow_patch import WorkflowContractError

    existing = {step['step_id'] for step in existing_steps}
    inventories = {}
    required = {}
    for change in changes:
        node = change.get('node') or {}
        args = node.get('arguments') or {}
        if (change.get('operation') == 'upsert' and node.get('tool') == DESIGN
                and args.get('list_seeds') is True and change['step_id'] not in existing
                and 'edit' not in args and 'edit' not in (node.get('input_bindings') or {})):
            base = args.get('output_dir') or conversation_root
            for output in node.get('expected_outputs') or ():
                path = output_path(output, base)
                if path.name == RESULT:
                    inventories[path] = change
    if not inventories:
        return []
    for change in changes:
        node = change.get('node') or {}
        args = node.get('arguments') or {}
        if (node.get('tool') == DESIGN and not args.get('list_seeds')
                and isinstance(args.get('edit'), str) and args['edit'] in EDIT
                and isinstance(args.get('input_path'), str)):
            path = Path(args['input_path'])
            if path in inventories:
                required.setdefault(path, set()).add(args['edit'])
    receipts = []
    for path, edits in required.items():
        source = inventories[path]
        if len(edits) != 1:
            raise WorkflowContractError('seed inventory has incompatible edit requirements', {
                'step_id': source['step_id'], 'executed': False, 'edits': sorted(edits),
                'next_action': 'Use a separate compatible inventory for each required edit.'})
        edit, = edits
        source['node']['arguments']['edit'] = edit
        receipts.append(dict(step_id=source['step_id'], tool=DESIGN, parameter='edit',
                             value=edit, source='downstream_edit_requirement'))
    return receipts


def cif_input_candidates(tool, arguments, nodes, ancestors, conversation_root):
    """Recognize the single-file or batch-CIF alternatives used by structure tools."""
    from .output_contract import normalize_output, output_path

    if (tool not in {"extract_features", "run_pacman_charge", "run_pore_analysis"}
            or {"cif_path", "cif_dir"} & arguments.keys()):
        return []
    choices = []
    for step in sorted(ancestors):
        node = nodes[step]
        base = (node.get("arguments") or {}).get("output_dir") or conversation_root
        for index, output in enumerate(node.get("expected_outputs", [])):
            spec = normalize_output(output)
            path = output_path(output, base)
            directory = spec["kind"] == "directory"
            pattern = spec.get("pattern", "") if directory else path.name
            if not pattern.lower().endswith(".cif"):
                continue
            batch = directory or any(char in pattern for char in "*?[")
            target = "cif_dir" if batch else "cif_path"
            if batch and not directory:
                path = path.parent
            choices.append(dict(step_id=step, output_index=index, parameter=target, path=str(path)))
    return choices


def membrane_input_issue(tool, arguments, nodes, ancestors, conversation_root):
    """Require a declared design producer for a receipt, while allowing independent CIFs."""
    from .membrane import DESIGN, RESULT
    from .output_contract import output_path

    path = Path(arguments["input_path"])
    if tool != DESIGN and path.suffix.lower() == ".cif":
        return None
    if path.name != RESULT:
        return "Expected a design receipt or a CIF for prediction."
    producers = []
    for step in ancestors:
        node = nodes[step]
        if node.get("tool") != DESIGN:
            continue
        base = node.get("arguments", {}).get("output_dir") or conversation_root
        if any(output_path(output, base) == path for output in node.get("expected_outputs", [])):
            producers.append(node)
    if len(producers) != 1:
        return "A membrane receipt requires one declared design ancestor."
    return artifact_issue(tool, "input_path", arguments, producers[0], path)


def cdft_material_artifact(relative):
    """Keep the compile-time alias and verified runtime handoff allowlists identical."""
    parts = relative.parts
    return (len(parts) == 3 and parts[0] == 'input_dir' and parts[1] not in ('.', '..')
            and parts[2] in {'output.dat', 'input.dat', 'hr.dat', 'solver.log', 'execution.json'})


def bind_cdft_analysis_files(contract, states, arguments):
    """Bind only managed files proven by one verified immediate cDFT producer."""
    from .recovery import result_object
    if contract.get('tool') != 'run_analysis_sandbox':
        return []
    proofs = []
    for field in ('input_files','input_tables'):
        for index, source in enumerate(arguments.get(field) or []):
            if not isinstance(source, dict) or not isinstance(source.get('path'), str):
                continue
            path = Path(source['path'])
            if not path.is_absolute() or '..' in path.parts or path.is_symlink():
                continue
            candidates = []
            for key in contract.get('depends_on', []):
                node = states.get(key) or {}
                producer = node.get('contract') or {}
                args = producer.get('arguments') or {}
                if (node.get('status') != 'succeeded' or not node.get('node_verification')
                        or producer.get('tool') != 'run_cdft' or args.get('action') != 'submit'
                        or not args.get('job_work_dir') or not node.get('jobs_confirmed_terminal')):
                    continue
                base = Path(args['job_work_dir'])
                receipt = result_object(node.get('result', {}))
                dossier = node.get('validation_dossier') or {}
                native = (dossier.get('method_facts') or {}).get('cdft_native') or {}
                if (dossier.get('verdict')!='pass' or not receipt.get('work_dir')
                        or receipt['work_dir'] != native.get('work_dir')
                        or dossier.get('attempt_id') != node.get('attempt_id') or not node.get('attempt_id')
                        or [str(receipt.get('job_id'))]!=list(map(str,node.get('job_ids',[])))):
                    continue
                actual = Path(receipt['work_dir'])
                if actual == base or not actual.is_relative_to(base) or actual.resolve()!=actual:
                    continue
                # A validated repair can supersede an explicit CSV outside the
                # work root. Only the exact approved source and repaired target
                # for this same attempt can follow it (never a basename match).
                if path.is_relative_to(base):
                    relative = path.relative_to(base)
                else:
                    repair = node.get('output_contract_repair') or {}
                    repaired = [{'kind': 'file', 'path': str(actual / 'results.csv')}]
                    if (repair.get('kind') != 'validation_dossier_contract_repair'
                            or not repair.get('evidence_call_id')
                            or repair.get('science_arguments_unchanged') is not True
                            or repair.get('no_resubmission') is not True
                            or repair.get('job_ids') != node.get('job_ids')
                            or args.get('output') != str(path)
                            or repair.get('before') != [{'kind': 'file', 'path': str(path)}]
                            or repair.get('after') != repaired
                            or producer.get('expected_outputs') != repaired):
                        continue
                    relative = Path('results.csv')
                target = actual/relative
                if relative == Path('results.csv'):
                    checksum = native.get('collected_csv_sha256')
                elif cdft_material_artifact(relative):
                    material = (native.get('materials') or {}).get(relative.parts[1]) or {}
                    checksum = (material.get('artifacts',{}).get(str(target)) or {}).get('sha256')
                else:
                    continue
                if (not checksum or source.get('expected_sha256',checksum)!=checksum
                        or target.resolve()!=target or not target.is_file()):
                    continue
                candidates.append(dict(parameter=f'{field}.{index}.path',source_step=key,
                    receipt_field='work_dir',approved_root=str(base),resolved_path=str(target),sha256=checksum))
            if len(candidates)==1 and not path.exists():
                proof=candidates[0]
                source['path']=proof['resolved_path']
                source['expected_sha256']=proof['sha256']
                proofs.append(proof)
    return proofs
