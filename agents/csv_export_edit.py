"""Recognize a narrow sort/limit delta in an unstarted, offline CSV leaf.

The main planner still authors the patch. Compare executable syntax, never
execute or import generated code. Unsupported shapes use normal negotiation.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re

from .workflow_patch import execution_contract


_ALIASES = {"扩散比": "diffusion_ratio", "吸附比": "adsorption_ratio", "乘积": "product",
            "名称": "name", "调和平均数": "harmonic_mean", "调和平均值": "harmonic_mean"}


def requests_additional_csv(text):
    """Recognize a positive request to append a CSV deliverable."""
    if not isinstance(text, str) or len(text) > 2048:
        return False
    if re.search(r'暂停|等确认|先确认|不要|禁止|取消|是否|能否|\?|？|'
                 r'\b(?:wait|pause|cancel|do not|instead|could|if)\b', text, re.I):
        return False
    return bool(re.search(
        r'(?:另外|额外|再|追加|补充)(?:给我|导出|生成|输出|提供|交付)?\s*(?:一份|一个)?\s*CSV\b'
        r'|\b(?:add|also (?:export|provide|deliver|include))\s+(?:an?\s+)?CSV\b', text, re.I))


def additional_csv_patch(existing, changes, goal, runtime, message):
    """Append an offline leaf over the same approved inputs and a fresh output."""
    from pathlib import Path

    if (not requests_additional_csv(message) or not goal.execution_authorized
            or goal.execution_mode != 'workflow' or runtime.get('user_paused') or len(changes) != 1):
        return None
    change = changes[0]
    node = change.get('node') or {}
    args = node.get('arguments') or {}
    if (change.get('operation') != 'upsert' or node.get('tool') != 'run_analysis_sandbox'
            or args.get('network_access') is not False or node.get('input_bindings')
            or node.get('resource_locks') or any(n['step_id'] == change.get('step_id') for n in existing)):
        return None
    outputs = args.get('declared_outputs') or []
    inputs = args.get('input_files') or []
    directory = Path(args.get('output_dir') or '')
    if (not inputs or len(outputs) != 1 or outputs[0].get('format') != 'csv'
            or not str(outputs[0].get('name', '')).lower().endswith('.csv')
            or not directory.is_absolute() or directory.exists()
            or node.get('expected_outputs') != [str(directory / 'artifacts' / outputs[0]['name'])]):
        return None
    approved = {n['step_id']: n for n in goal.approved_nodes}
    old_nodes = runtime.get('nodes') or {}
    for prior in existing:
        key = prior['step_id']
        native = old_nodes.get(key) or {}
        if (prior.get('tool') != 'run_analysis_sandbox' or key not in approved
                or execution_contract(prior) != execution_contract(approved[key])
                or native.get('status') != 'succeeded' or not native.get('token')
                or (prior.get('arguments') or {}).get('input_files') != inputs
                or node.get('depends_on', []) not in ([], [key])):
            continue
        return {'source_step': key, 'source_token': native.get('token')}
    return None


def _requested_order(text, columns):
    if (not isinstance(text, str) or not 0 < len(text) <= 2048
            or not re.search(r"CSV|导出|export", text, re.I)
            or not re.search(r"(?:直接|立即)(?:继续|执行|推进)|\b(?:continue|proceed|execute) (?:now|directly)\b", text, re.I)
            or re.search(r"不(?:要|准|许|应|可|能|用|必|再)|禁止|别|能否|是否|如果|或者|暂停|先等|等待|确认|假设|取消|"
                         r"[?？“”\"'\x60]|\b(?:not|never|if|or|could|would|wait|pause|cancel|confirm)\b", text, re.I)):
        return None
    orders = re.findall(r"(?:按|\bby\s+)\s*([a-z0-9_]+|[\u4e00-\u9fff]+?)\s*"
                        r"(降序|升序|从大到小|从小到大|从高到低|从低到高|descending\b|ascending\b)", text, re.I)
    limits = re.findall(r"(?:前\s*([1-9][0-9]{0,5})\s*(?:条|行|个)|\b(?:first|top)\s+([1-9][0-9]{0,5})\b)", text, re.I)
    if len(orders) != 1 or len(limits) != 1:
        return None
    label, direction = orders[0]
    key = _ALIASES.get(label, label)
    matches = [i for i, name in enumerate(columns) if name.casefold() in {key.casefold(), label.casefold()}]
    if len(matches) != 1:
        return None
    return matches[0], direction.lower() in {"降序", "从大到小", "从高到低", "descending"}, int("".join(limits[0]))


def requested_csv_revision(text, approved_nodes):
    """Identify an explicit new ranking target without granting execution rights."""
    for node in approved_nodes:
        if node.get("tool") != "run_analysis_sandbox":
            continue
        for output in node.get("arguments", {}).get("declared_outputs", []):
            columns = output.get("required_columns")
            if (output.get("format") == "csv" and isinstance(columns, list)
                    and all(isinstance(name, str) for name in columns) and _requested_order(text, columns)):
                return True
    return False


def _call(statement, name):
    if not isinstance(statement, ast.Expr) or not isinstance(statement.value, ast.Call):
        return None
    call = statement.value
    if not isinstance(call.func, ast.Attribute) or call.func.attr != name or not isinstance(call.func.value, ast.Name):
        return None
    return call


def _shape(script, columns):
    """Normalize only the three literal controls in a final list.sort + writerows."""
    if not isinstance(script, str) or len(script.encode()) > 65536:
        return None
    tree = ast.parse(script)
    order = _call(tree.body[-2], "sort")
    block = tree.body[-1]
    if (not order or order.args or not isinstance(block, ast.With) or len(block.body) != 3
            or any(k.arg not in {"key", "reverse"} for k in order.keywords)):
        return None
    options = {k.arg: k.value for k in order.keywords}
    if len(options) != len(order.keywords):
        return None
    key = options["key"]
    reverse = ast.literal_eval(options["reverse"]) if "reverse" in options else False
    if (type(reverse) is not bool or not isinstance(key, ast.Lambda) or len(key.args.args) != 1
            or key.args.defaults or key.args.kwonlyargs or key.args.posonlyargs or key.args.kwarg or key.args.vararg
            or not isinstance(key.body, ast.Subscript) or not isinstance(key.body.value, ast.Name)
            or key.body.value.id != key.args.args[0].arg):
        return None
    index = ast.literal_eval(key.body.slice)
    if type(index) is not int or not 0 <= index < len(columns):
        return None
    header, output = _call(block.body[-2], "writerow"), _call(block.body[-1], "writerows")
    if (not header or not output or output.func.value.id != header.func.value.id
            or len(header.args) != 1 or list(ast.literal_eval(header.args[0])) != columns
            or len(output.args) != 1 or output.keywords):
        return None
    rows = output.args[0]
    limit = None
    if isinstance(rows, ast.Subscript):
        part = rows.slice
        if not isinstance(part, ast.Slice) or part.lower or part.step:
            return None
        limit = ast.literal_eval(part.upper)
        if type(limit) is not int or limit < 1:
            return None
        rows = rows.value
    if not isinstance(rows, ast.Name) or rows.id != order.func.value.id:
        return None
    key.body.slice = ast.Constant(0)
    order.keywords = [ast.keyword(arg="key", value=key)]
    output.args[0] = rows
    return (index, reverse, limit), ast.dump(tree)


def csv_edit_proof(before, after, steps, goal, message):
    """Produce only typed metadata for a uniquely identified terminal export."""
    try:
        step = before["step_id"]
        previous = execution_contract(before)
        edited = execution_contract(after)
        args = previous["arguments"]
        if (not goal.execution_authorized or goal.requires_plan_approval or goal.execution_mode != "workflow"
                or len([s for s in steps if s.get("tool") == "run_analysis_sandbox" and "expected_outputs" in s]) != 1
                or any(step in (s.get("depends_on") or []) for s in steps)
                or args.get("network_access") is not False or not args.get("input_files")
                or before.get("status") != "pending" or after["step_id"] != step):
            return None
        approved, = [n for n in goal.approved_nodes if n["step_id"] == step]
        original = args.pop("script")
        revised = edited["arguments"].pop("script")
        encode = lambda value: json.dumps(value, sort_keys=True, allow_nan=False)
        if encode(execution_contract(before)) != encode(execution_contract(approved)) or encode(previous) != encode(edited):
            return None
        output, = args["declared_outputs"]
        columns = output["required_columns"]
        if (output["format"] != "csv" or not isinstance(columns, list) or not columns
                or not all(isinstance(c, str) and c for c in columns)):
            return None
        request = _requested_order(message, columns)
        if not request or request[2] < output.get("min_rows", 0):
            return None
        old, old_ast = _shape(original, columns)
        new, new_ast = _shape(revised, columns)
        if (new != request or new == old or old_ast != new_ast
                or old[2] is not None and new[2] > old[2]):
            return None
        def describe(order, script):
            return dict(column=columns[order[0]], descending=order[1], limit=order[2],
                        script_sha256=hashlib.sha256(script.encode()).hexdigest())
        return dict(step_id=step, argument="script", goal_field="csv_order_limit",
                    before=describe(old, original), after=describe(new, revised))
    except (ValueError, TypeError, AttributeError, IndexError, KeyError, SyntaxError, RecursionError, OverflowError):
        return None
