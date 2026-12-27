"""Declared path semantics for automatic dependency receipt bindings.

A collection root defines a hierarchy, not a single producer's child. More
interfaces may declare this policy without changing any workflow/node identity.
"""
from pathlib import Path


CONTAINER_INPUTS = {
    'analyze_gcmc_screening': frozenset({'work_dir'}),
}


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
