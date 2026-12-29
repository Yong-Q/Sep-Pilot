"""Recognize narrow user-requested edits in an unstarted, offline CSV leaf.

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


def _encoded(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


_TABLE_ATTRIBUTES = frozenset((
    "DictReader DictWriter reader writer writerow writerows writeheader fieldnames dump dumps "
    "path basename splitext makedirs mkdir parent stem open read read_text read_bytes write "
    "numerator denominator as_tuple digits is_finite is_zero name removesuffix removeprefix adjusted quantize scaleb floor ceil log log10 sqrt exp isfinite mean median stdev "
    "append extend sort get keys items values setdefault issubset intersection update join replace split splitlines "
    "strip lstrip rstrip startswith endswith lower upper casefold sub search fullmatch group I"
).split())


_READER_FIELDS = frozenset(
    {'line_num', 'dialect', 'restkey', 'restval', 'union', 'difference', 'isdisjoint',
     'symmetric_difference', 'issuperset', 'isnumeric', 'isdigit', 'isdecimal', 'isalpha',
     'isascii', 'isidentifier', 'isprintable', 'isspace', 'isupper', 'islower', 'splitlines'})


def _reader_signatures(script):
    """Identify unchanged top-level helper definitions and their exact call sites."""
    from collections import defaultdict
    tree = ast.parse(script)
    definitions, calls = defaultdict(list), defaultdict(list)
    for fn in tree.body:
        if isinstance(fn, ast.FunctionDef):
            definitions[fn.name].append(ast.dump(fn))
    for item in ast.walk(tree):
        if isinstance(item, ast.Call) and isinstance(item.func, ast.Name) and item.func.id in definitions:
            calls[item.func.id].append(ast.dump(item))
    return {name: (bodies[0], calls[name]) for name, bodies in definitions.items()
            if len(bodies) == 1 and calls[name]}


def _preserved_value_methods(tree, unchanged):
    """Recognize operations on local built-in values in an unchanged helper.

    A new method, call site, binding or helper body must pass the ordinary
    checks. A frozen helper may use public, non-mutating operations on
    locally constructed sequences, without extending filesystem access.
    """
    builtins = {'sorted': list, 'list': list, 'tuple': tuple, 'str': str,
                'dict': dict, 'set': set, 'frozenset': frozenset}
    shadowed = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)
                and isinstance(n.ctx, ast.Store)}
    shadowed.update(n.arg for n in ast.walk(tree) if isinstance(n, ast.arg))
    shadowed.update(n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef)))
    shadowed.update(n.asname or n.name for n in ast.walk(tree) if isinstance(n, ast.alias))
    safe = set()
    # Module-level container operations may update private scratch data.
    # Verify the constructor and single local binding, not the variable name.
    stores = [n.id for n in ast.walk(tree) if isinstance(n, ast.Name)
              and isinstance(n.ctx, (ast.Store, ast.Del))]
    local = {}
    for stmt in tree.body:
        if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)
                and isinstance(stmt.value, ast.Call) and isinstance(stmt.value.func, ast.Name)):
            name, init = stmt.targets[0].id, stmt.value.func.id
            if stores.count(name) == 1 and init in builtins and init not in shadowed:
                local[name] = (builtins[init], stmt.lineno)
    for stmt in tree.body:
        if any(isinstance(x, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef,
                              ast.Lambda, ast.ExceptHandler, ast.Match)) for x in ast.walk(stmt)):
            continue
        for call in ast.walk(stmt):
            if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute):
                continue
            receiver = call.func.value
            if not isinstance(receiver, ast.Name) or receiver.id not in local:
                continue
            kind, line = local[receiver.id]
            if (line < call.lineno and not call.func.attr.startswith('_')
                    and callable(getattr(kind, call.func.attr, None))):
                safe.add(id(call.func))
    for fn in tree.body:
        if (not isinstance(fn, ast.FunctionDef) or fn.name not in unchanged or fn.decorator_list
                or any(isinstance(n, (ast.Global, ast.Nonlocal, ast.Lambda, ast.ClassDef,
                                      ast.AsyncFunctionDef, ast.ExceptHandler, ast.Import, ast.ImportFrom))
                       or (isinstance(n, ast.FunctionDef) and n is not fn) for n in ast.walk(fn))):
            continue
        stores = [n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)]
        local = {}
        for stmt in fn.body:
            if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)
                    and isinstance(stmt.value, ast.Call) and isinstance(stmt.value.func, ast.Name)):
                key, constructor = stmt.targets[0].id, stmt.value.func.id
                if stores.count(key) == 1 and constructor in builtins and constructor not in shadowed:
                    local[key] = (builtins[constructor], stmt.lineno)
        for n in ast.walk(fn):
            if not isinstance(n, ast.Call) or not isinstance(n.func, ast.Attribute):
                continue
            receiver = n.func.value
            if not isinstance(receiver, ast.Name) or receiver.id not in local:
                continue
            kind, line = local[receiver.id]
            if n.lineno <= line or n.func.attr.startswith('_'):
                continue
            # Restrict mutable receivers to methods shared with their
            # immutable counterpart. No user-defined methods or reflection.
            interface = {list: tuple, set: frozenset}.get(kind, kind)
            if kind is dict and n.func.attr not in ('get', 'keys', 'values', 'items', 'copy'):
                continue
            if callable(getattr(interface, n.func.attr, None)) and callable(getattr(kind, n.func.attr, None)):
                safe.add(id(n.func))
    return safe


def _static_mount(expr, parameter, argument, depth=0):
    """Resolve only literal sandbox paths, never evaluate user code."""
    from pathlib import PurePosixPath
    if depth > 12:
        return None
    def part(child):
        return _static_mount(child, parameter, argument, depth + 1)
    if isinstance(expr, ast.Constant) and type(expr.value) is str:
        return expr.value
    if isinstance(expr, ast.Name) and expr.id == parameter:
        return argument
    if isinstance(expr, ast.JoinedStr):
        parts = []
        for value in expr.values:
            if isinstance(value, ast.FormattedValue):
                if value.conversion != -1 or value.format_spec:
                    return None
                value = value.value
            text = part(value)
            if text is None:
                return None
            parts.append(text)
        return ''.join(parts)
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Div)):
        lhs, rhs = part(expr.left), part(expr.right)
        if lhs is None or rhs is None:
            return None
        if isinstance(expr.op, ast.Add):
            return lhs + rhs
        fragments = [lhs,rhs]
    elif (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name)
          and expr.func.id in ('Path','PurePosixPath') and expr.args and not expr.keywords):
        fragments = [part(x) for x in expr.args]
    else:
        return None
    if (not all(fragments) or any(PurePosixPath(f).is_absolute() for f in fragments[1:])
            or any('..' in PurePosixPath(f).parts for f in fragments)):
        return None
    return str(PurePosixPath(*fragments))


def _table_labels(arguments, inputs, outputs, unchanged_readers=()):
    """Conservative script eligibility, independent of sandbox enforcement."""
    from .sandbox_planning_contract import local_data_export

    if not local_data_export(arguments):
        raise ValueError('not a local table export')
    tree = ast.parse(arguments['script'])
    names, paths, reads, writes, labels, rows = {}, set(), set(), set(), set(), set()

    def literal(expr):
        if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
            return expr.value
        if isinstance(expr, ast.Name):
            return names.get(expr.id)
        if (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name)
                and expr.func.id == 'Path' and len(expr.args) == 1):
            return literal(expr.args[0])
        return None

    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            key = stmt.targets[0].id
            names[key] = literal(stmt.value) if key not in names else None
    # Local CSV reader helpers may receive paths as explicit positional
    # literals. Only propagate one unmodified parameter with every direct
    # call known, never a computed path, a default argument or a callback.
    helper_paths = {}
    path_fragments = set()
    preserved_fields = _preserved_value_methods(tree, unchanged_readers)
    for fn in tree.body:
        if not isinstance(fn, ast.FunctionDef) or fn.decorator_list or not fn.args.args:
            continue
        if fn.args.posonlyargs or len(fn.args.defaults) >= len(fn.args.args):
            continue
        parameter = fn.args.args[0].arg
        if any(isinstance(n, (ast.Lambda, ast.ClassDef, ast.AsyncFunctionDef))
               or isinstance(n, ast.FunctionDef) and (n is not fn or n.name == parameter)
               or isinstance(n, ast.Name) and n.id == parameter and not isinstance(n.ctx, ast.Load)
               for n in ast.walk(fn)):
            continue
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Name) and n.func.id == fn.name]
        if not calls or any(not n.args or not isinstance(n.args[0], ast.Constant)
                            or not isinstance(n.args[0].value, str) for n in calls):
            continue
        uses = [n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == fn.name]
        if {id(n) for n in uses} != {id(n.func) for n in calls}:
            continue
        for call in ast.walk(fn):
            if not isinstance(call, ast.Call):
                continue
            if isinstance(call.func, ast.Name) and call.func.id == 'open' and call.args:
                operand = call.args[0]
            elif isinstance(call.func, ast.Attribute) and call.func.attr == 'open':
                operand = call.func.value
            else:
                continue
            if not any(isinstance(n, ast.Name) and n.id == parameter for n in ast.walk(operand)):
                continue
            resolved = {_static_mount(operand, parameter, n.args[0].value) for n in calls}
            if resolved <= inputs:
                path_fragments.update(id(v) for v in ast.walk(operand) if isinstance(v, ast.Constant))
                helper_paths[id(call)] = resolved
                if fn.name in unchanged_readers:
                    # Permit unchanged *data* diagnostics in a verified CSV
                    # reader, never new I/O or dynamic access capabilities.
                    preserved_fields.update(id(item) for item in ast.walk(fn)
                        if isinstance(item, ast.Attribute) and item.attr in _READER_FIELDS)

    # A dictionary bound to a literal or comprehension can supply the
    # lookup key for sorted(). No reflective attribute access is permitted.
    mappings = {n.targets[0].id for n in ast.walk(tree)
                if isinstance(n, ast.Assign) and len(n.targets) == 1
                and isinstance(n.targets[0], ast.Name) and isinstance(n.value, (ast.Dict, ast.DictComp))}
    for call in ast.walk(tree):
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == 'sorted':
            for kw in call.keywords:
                if (kw.arg == 'key' and isinstance(kw.value, ast.Attribute)
                        and kw.value.attr == '__getitem__' and isinstance(kw.value.value, ast.Name)
                        and kw.value.value.id in mappings):
                    preserved_fields.add(id(kw.value))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith('/'):
            if id(node) not in path_fragments:
                paths.add(node.value)
        # DictWriter may derive its schema directly from records. Follow
        # actual writes to record keys, never mere lookups or log strings.
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store):
            key = literal(node.slice)
            if key:
                labels.add(key)
        if (isinstance(node, ast.Call)
                and ((isinstance(node.func, ast.Name) and node.func.id == 'dict')
                     or (isinstance(node.func, ast.Attribute) and node.func.attr == 'update'))):
            labels.update(k.arg for k in node.keywords if k.arg)
        if isinstance(node, (ast.List, ast.Tuple, ast.Dict, ast.JoinedStr)):
            for child in ast.iter_child_nodes(node):
                value = literal(child)
                if value:
                    labels.update(value.split(','))
        if isinstance(node, ast.ImportFrom) and (node.level or node.module == 'os'
                or any(a.name.startswith(('_', '*')) for a in node.names)):
            raise ValueError('unsupported import')
        if isinstance(node, ast.Name) and node.id in {
                'getattr', 'setattr', 'delattr', 'vars', 'globals', 'locals', 'breakpoint', '__builtins__'}:
            raise ValueError('dynamic access')
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == 'write_text'):
            output = literal(node.func.value)
            if output not in outputs or output in writes:
                raise ValueError('unapproved file write')
            writes.add(output)
            preserved_fields.add(id(node.func))
        if (isinstance(node, ast.Attribute) and node.attr not in _TABLE_ATTRIBUTES
                and id(node) not in preserved_fields):
            raise ValueError('unsupported side effect')
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        if (isinstance(fn, ast.Attribute) and fn.attr == 'writerow' and node.args
                and isinstance(node.args[0], (ast.List, ast.Tuple)) and node.args[0].elts):
            label = node.args[0].elts[0]
            if isinstance(label, ast.Constant) and isinstance(label.value, str):
                rows.add(label.value)
        elif isinstance(fn, ast.Attribute) and fn.attr in {'read_text', 'read_bytes'}:
            reads.add(literal(fn.value))
        elif ((isinstance(fn, ast.Name) and fn.id == 'open')
              or (isinstance(fn, ast.Attribute) and fn.attr == 'open')):
            path, args = ((literal(node.args[0]), node.args[1:]) if isinstance(fn, ast.Name)
                          else (literal(fn.value), node.args))
            mode = literal(args[0]) if args else next((literal(k.value) for k in node.keywords if k.arg == 'mode'), 'r')
            if mode not in {'r', 'rt', 'w', 'wt'} or any(k.arg in {None, 'opener'} for k in node.keywords):
                raise ValueError('unsupported file mode')
            if id(node) in helper_paths:
                if not mode.startswith('r'):
                    raise ValueError('reader helper cannot write')
                reads.update(helper_paths[id(node)])
            elif mode.startswith('r'):
                reads.add(path)
            elif path not in writes:
                writes.add(path)
            else:
                raise ValueError('duplicate write')
    if (not inputs <= reads or reads - inputs - outputs or writes != outputs
            or paths - inputs - outputs - {'/output', '/inputs', '/'}):
        raise ValueError('changed table paths')
    return labels, rows


def _table_delta(left, right, metric, source_header=(), *, ranking=False):
    """Remove only a verified additive change before comparing all fields."""
    old, = [o for o in left['declared_outputs'] if o['format'] == 'csv']
    new, = [o for o in right['declared_outputs'] if o['format'] == 'csv']
    a, b = old.pop('min_rows', 1), new.pop('min_rows', 1)
    cols, updated = old.pop('required_columns'), new.pop('required_columns')
    if (type(a) is not int or type(b) is not int or not 1 <= a <= b <= 50000
            or not isinstance(cols, list) or not cols or not isinstance(updated, list)
            or not all(isinstance(c, str) and c for c in updated)
            or len(set(updated)) != len(updated) or [c for c in updated if c in cols] != cols):
        return False
    added = set(updated) - set(cols)
    ranked = {c for c in added if re.search(r'(?:^rank_|_rank(?:_desc|_asc)?$|排名$|名次$)', c, re.I)}
    paired_rank = ranking and len(added) == 2 and len(ranked) == 1
    if (len(added) > 1 and not paired_rank or (not added and (a == b or not metric))
            or (metric and added and (added - ranked if paired_rank else added) != {metric})):
        return False
    outputs = left['declared_outputs']
    if len(outputs) == 2 and metric:
        side, = [o for o in outputs if o['format'] == 'json']
        revised, = [o for o in right['declared_outputs'] if o['format'] == 'json']
        if _encoded(side) != _encoded(revised):
            schema = revised['json_schema']
            if schema['properties'].pop(metric) not in (
                    {'type': 'number'}, {'type': 'integer'}, {'type': 'string'}):
                return False
            schema['required'].remove(metric)
    inputs = {'/inputs/' + (item.get('input_id') or f'input{i}') + '.csv'
              for i, item in enumerate(left['input_files'])}
    files = {'/output/' + o['name'] for o in outputs}
    if any(not isinstance(a.get('script'), str) or len(a['script']) > 65536 for a in (left, right)):
        return False
    original = _reader_signatures(left['script'])
    revised = _reader_signatures(right['script'])
    unchanged = {name for name in original if original[name] == revised.get(name)}
    previous, old_rows = _table_labels(left, inputs, files, unchanged)
    current, _ = _table_labels(right, inputs, files, unchanged)
    if not old_rows <= current:
        return False
    inherited = set(source_header) if all('.fieldnames' in a['script'] for a in (left, right)) else set()
    if (not (added or {metric}) <= current - previous - inherited
            or not set(updated) <= current | inherited):
        return False
    left.pop('script')
    right.pop('script')
    return True


def pending_table_extension(existing, changes, goal, runtime, message):
    """Recognize an authenticated extension of one unstarted offline CSV leaf.

    Return no receipt for ambiguous text, stale evidence or unsupported scripts.
    The session separately checks the authenticated user turn at commit time.
    """
    if not isinstance(message, str) or not 0 < len(message) <= 2048:
        return None
    text = re.sub(r'(?:不要|禁止|不)(?:重复提交|重算|重新提交)(?=[，。；,;\s]|$)', '', message)
    # A trailing request to discuss applicability is not a request for
    # permission to edit. Keep questions about the edit itself ambiguous.
    text = re.sub(r'(?<=[，。；])(?:请)?(?:说明|分析|判断)(?:能否|是否)(?:用于|支持|说明|推断)', '', text)
    if (re.search(r'不|暂停|确认|禁止|取消|能否|是否|如果|暂缓|拒绝|考虑|别|先等|等待|假设|或者|示例|例如|停止|撤回|勿|仅讨论|重算|重新提交|'
                  r'[?？“”‘’"\x27\x60]|\b(?:not|never|no|pause|if|wait|cancel|instead|could|without|confirm|approve|maybe|should|would|or|example)\b', text, re.I)
            or not re.search(r'继续|直接执行|\b(?:proceed|continue)\b', text, re.I)
            or not re.search(r'结果表|表格|同一(?:张|份)?表|\b(?:table|csv)\b', text, re.I)
            or not re.search(r'增加|添加|追加|新增|\b(?:add|append|include)\b', text, re.I)):
        return None
    labels = re.findall(r'(?:增加|添加|追加|新增|\b(?:add|append|include)\s+(?:the\s+)?)\s*'
                        r'([a-z][a-z0-9_]*)\s*(?:指标|列|字段|metric\b|column\b|field\b)', text, re.I)
    if len(labels) > 1 or (not labels and not re.search(
            r'(?:增加|新增|添加|追加)[^，。；]{1,64}(?:列|字段|指标|归一)|'
            r'\b(?:add|append|include)\b[^.,;]{1,64}\b(?:metric|column|field)\b', text, re.I)):
        return None
    try:
        ranking = bool(re.search(r'排序|名次|排名|\brank(?:s|ing)?\b', text, re.I))
        return _pending_table_receipt(existing, changes, goal, runtime, message, labels[0] if labels else None,
                                      ranking=ranking)
    except (ValueError, TypeError, AttributeError, IndexError, KeyError, SyntaxError, RecursionError, OverflowError):
        return None


def _pending_table_receipt(existing, changes, goal, runtime, message, metric, *, ranking=False):
    from pathlib import Path

    change, = changes
    step = change['step_id']
    before, = [n for n in existing if n.get('step_id') == step]
    after = change['node']
    nodes = runtime['nodes']
    current = nodes[step]
    if (not goal.execution_authorized or goal.execution_mode != 'workflow'
            or runtime.get('user_paused') or runtime['status'] != 'active'
            or type(runtime['plan_version']) is not int or runtime['plan_version'] != goal.approved_plan_version
            or change['operation'] != 'upsert' or after.get('step_id', step) != step
            or before['status'] != 'pending' or current['status'] != 'pending'
            or any(n.get(k) for n in (before, current)
                   for k in ('token', 'attempt_id', 'job_ids', 'attempt_history', 'result_ref', 'started_at'))
            or not after['depends_on']):
        return None
    approved = {n['step_id']: n for n in goal.approved_nodes}
    # A reviewed pore/table plan can also contain simple readbacks. They
    # remain pending with exactly their original path and binding.
    from .supplied_gas_scope import existing_join_receipt
    evidence = existing_join_receipt(goal, runtime, existing, step)
    consumers = ({k for k,n in nodes.items() if step in n.get('contract', {}).get('depends_on', [])}
                 | {n['step_id'] for n in [*existing, *goal.approved_nodes] if step in n.get('depends_on', [])})
    if consumers and (not evidence or not consumers <= set(evidence['readers'])):
        return None
    prior, proposed = execution_contract(before), execution_contract(after)
    if (len(approved) != len(goal.approved_nodes)
            or _encoded(prior) != _encoded(execution_contract(approved[step]))
            or _encoded(prior) != _encoded(execution_contract(current['contract']))
            or prior['tool'] != 'run_analysis_sandbox' or prior['input_bindings'] or prior['resource_locks']):
        return None
    sources, tokens = set(), {}
    if evidence:
        sources.add(evidence['path'])
    for key in prior['depends_on']:
        node = nodes[key]
        if evidence and key in evidence['readers']:
            continue
        if (node['status'] not in {'running', 'waiting_jobs', 'prefinish', 'succeeded'} or not node.get('token')
                or _encoded(execution_contract(node['contract'])) != _encoded(execution_contract(approved[key]))):
            return None
        tokens[key] = node['token']
        sources.update(approved[key]['expected_outputs'])
    left, right = prior['arguments'], proposed['arguments']
    dest = Path(left['output_dir'])
    outputs = left['declared_outputs']
    if (left['network_access'] is not False or not left['input_files']
            or any(i['format'] != 'csv' or i['path'] not in sources for i in left['input_files'])
            or not dest.is_absolute() or dest.exists() or dest.is_symlink()
            or len(outputs) not in (1, 2) or any(Path(o['name']).name != o['name'] for o in outputs)
            or prior['expected_outputs'] != [str(dest / 'artifacts' / o['name']) for o in outputs]
            or not _table_delta(left, right, metric, (evidence or {}).get('header', ()), ranking=ranking)
            or _encoded(prior) != _encoded(proposed)):
        return None
    original = before['arguments']
    old_csv, = [item for item in original['declared_outputs'] if item['format'] == 'csv']
    new_csv, = [item for item in after['arguments']['declared_outputs'] if item['format'] == 'csv']
    extra = set(new_csv['required_columns']) - set(old_csv['required_columns'])
    verification = {}
    if extra:
        column = next((name for name in new_csv['required_columns'] if name in extra
                       and not re.search(r'(?:^rank_|_rank(?:_desc|_asc)?$|排名$|名次$)',name,re.I)), None)
        if column is None:
            column, = extra
        verification['preserve_table'] = dict(column=column, name=old_csv['name'],
            script_sha256=hashlib.sha256(original['script'].encode()).hexdigest())
        if len(extra) > 1:
            verification['preserve_table']['extra_columns'] = sorted(extra)
        if evidence:
            verification['preserve_table']['supplied_source'] = {
                k: evidence[k] for k in ('path', 'sha256')}
    return dict(**verification, step_id=step, plan_version=runtime['plan_version'],
                message_sha256=hashlib.sha256(message.encode()).hexdigest(),
                patch_sha256=hashlib.sha256(_encoded([changes, tokens, evidence] if evidence else [changes, tokens]).encode()).hexdigest())
