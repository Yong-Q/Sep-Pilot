"""Fresh registered sandbox contracts and bounded, advisory path validation."""
import ast
import json
import re
from pathlib import PurePosixPath


_TABLE_GUIDANCE = (
    'For local tabular analysis in run_analysis_sandbox, set network_access=false explicitly on new nodes. '
    'Give each new node a fresh absolute output_dir in this session, separate from upstream directories. '
    'Read /inputs/<input_id>.<mounted suffix>, write /output/<name>, and declare output_dir/artifacts/<name>. '
    'For a requested metric addition, preserve input_files (including source units), permissions and existing paths. '
    'Update only the unstarted export script and the matching output schema (required_columns or min_rows). '
    'Do not resubmit upstream work or infer approval.'
)


def current_sandbox_contract(registry, goal, agent_name):
    from .sandbox_execution_policy import sandbox_requested

    if agent_name != 'lead-orchestrator':
        return ''
    sandbox = registry.get('run_analysis_sandbox')
    patch = registry.get('propose_workflow_patch')
    if sandbox is None or patch is None:
        return ''
    if not sandbox_requested(goal):
        # An ordinary table request needs no full sandbox schema or permission
        # change. Keep this reminder out of unrelated prompts.
        data = goal.to_dict() if hasattr(goal, 'to_dict') else (goal or {})
        texts = [data.get('original_goal'), data.get('active_goal')]
        if not any(re.search(r'(?<![a-z])(?:csv|tsv)(?![a-z])|结果表|表格|\btable\b', str(t), re.I)
                   for t in texts):
            return ''
        return '\n[LOCAL TABLE PLANNING]\n' + _TABLE_GUIDANCE + '\n'
    try:
        bindings = patch.input_schema['properties']['changes']['items']['properties']['node']['properties']['input_bindings']
    except (KeyError, TypeError):
        return ''
    value = {'tool': sandbox.to_claude_schema(), 'input_bindings_schema': bindings,
             'table_guidance': _TABLE_GUIDANCE,
             'scope': 'Current registry contract, not an execution grant. Bind a source-derived scalar only when the user approved that dataflow; never invent evidence or override explicit conditions.'}
    return '\n[CURRENT SANDBOX DATA CONTRACT]\n' + json.dumps(value, ensure_ascii=False, separators=(',', ':')) + '\n'


def local_data_export(arguments):
    """Pick a smaller runtime for pure tabular transforms, never grant access."""
    outputs = arguments.get('declared_outputs')
    if (not isinstance(outputs, list) or not outputs or not arguments.get('input_files')
            or not all(isinstance(o, dict) and o.get('format') in ('csv', 'json') for o in outputs)):
        return False
    script = arguments.get('script')
    if not isinstance(script, str) or len(script) > 65536:
        return False
    try:
        tree = ast.parse(script)
    except (SyntaxError, ValueError, RecursionError):
        return False
    modules = set()
    for item in ast.walk(tree):
        if isinstance(item, ast.Import):
            modules.update(alias.name for alias in item.names)
        elif isinstance(item, ast.ImportFrom):
            modules.add(item.module)
        elif isinstance(item, ast.Name) and item.id in {'exec', 'eval', '__import__', 'compile'}:
            return False
    return bool(modules & {'csv', 'json'}) and modules <= {
        'csv', 'json', 'math', 'pathlib', 'statistics', 'decimal', 'fractions', 'collections', 'itertools', 'operator', 'os', 'os.path', 're'}


def obvious_sandbox_path_issues(script):
    """Catch only statically obvious file operations; sandbox remains authoritative."""
    if not isinstance(script,str):return []
    try:tree=ast.parse(script)
    except (SyntaxError,ValueError):return []
    values={}
    stores={}
    for item in ast.walk(tree):
        if isinstance(item,ast.Name) and isinstance(item.ctx,(ast.Store,ast.Del)):
            stores[item.id]=stores.get(item.id,0)+1
        elif isinstance(item,ast.arg):stores[item.arg]=stores.get(item.arg,0)+1
    def literal(node):
        if isinstance(node,ast.Constant) and isinstance(node.value,str):return node.value
        if isinstance(node,ast.Name):return values.get(node.id)
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='Path' and len(node.args)==1:return literal(node.args[0])
        if isinstance(node,ast.BinOp) and isinstance(node.op,ast.Div):
            left,right=literal(node.left),literal(node.right)
            if isinstance(left,str) and isinstance(right,str):return str(PurePosixPath(left)/right)
        return None
    for item in tree.body:
        if (isinstance(item,ast.Assign) and len(item.targets)==1 and isinstance(item.targets[0],ast.Name)
                and stores.get(item.targets[0].id)==1):
            value=literal(item.value)
            if isinstance(value,str):values[item.targets[0].id]=value
    issues=[];guarded=set()
    for item in ast.walk(tree):
        if isinstance(item,ast.Try) and any(
                handler.type is None or isinstance(handler.type,ast.Name)
                and handler.type.id in {'OSError','PermissionError','Exception'} for handler in item.handlers):
            for body_item in item.body:guarded.update(id(child) for child in ast.walk(body_item))
    operations={'open','read_text','read_bytes','write_text','write_bytes','mkdir','unlink','rename','replace'}
    for item in ast.walk(tree):
        if not isinstance(item,ast.Call) or id(item) in guarded:continue
        function=item.func
        name=function.id if isinstance(function,ast.Name) else function.attr if isinstance(function,ast.Attribute) else ''
        if name not in operations:continue
        path=(literal(function.value) if isinstance(function,ast.Attribute) and name!='open' else
              literal(item.args[0]) if item.args else None)
        if not isinstance(path,str) or not path.startswith('/'):continue
        p=PurePosixPath(path)
        if p==PurePosixPath('/output/artifacts') or PurePosixPath('/output/artifacts') in p.parents:
            issue='sandbox output files must be written directly under /output; the host publishes the artifacts directory'
        elif p==PurePosixPath('/output') or PurePosixPath('/output') in p.parents or p==PurePosixPath('/inputs') or PurePosixPath('/inputs') in p.parents or p==PurePosixPath('/tmp') or PurePosixPath('/tmp') in p.parents:
            continue
        elif any(p==PurePosixPath(prefix) or PurePosixPath(prefix) in p.parents for prefix in ('/usr','/lib','/lib64','/dev')):
            # These runtime mounts can exist in the namespace; permissions
            # and the isolated worker remain authoritative for each access.
            continue
        else:
            issue='host absolute paths are unavailable inside the sandbox; use the selected /inputs path'
        if issue not in issues:issues.append(issue)
    return issues


def sandbox_input_path_issues(script, input_files):
    """Identify unconditional reads of an unmapped input before scheduling.

    Runtime metadata and optional probes are not user files. Only flag
    unambiguous missing literal paths, never rewrite the script or the inputs.
    """
    from .plot_input_adapter import FORMATS, ID, TEXT_SUFFIXES
    if (not isinstance(script, str) or len(script) > 65536
            or not isinstance(input_files, list) or not input_files):
        return []
    paths = set()
    for index, descriptor in enumerate(input_files):
        if not isinstance(descriptor, dict) or not isinstance(descriptor.get('path'), str):
            return []
        name = descriptor.get('input_id') or 'input' + str(index)
        suffix = PurePosixPath(descriptor['path']).suffix.lower()
        fmt = descriptor.get('format')
        if fmt is None:
            fmt = 'text' if suffix in TEXT_SUFFIXES else suffix.removeprefix('.')
        if (not isinstance(name, str) or not ID.fullmatch(name)
                or not isinstance(fmt, str) or fmt not in FORMATS):
            return []
        paths.add('/inputs/' + name + FORMATS[fmt])
    try:
        tree = ast.parse(script)
    except (SyntaxError, ValueError, RecursionError):
        return []

    # Only propagate single-assignment names. A later reassignment or shadow
    # makes the static inference ambiguous, even if the text happens to match.
    from collections import Counter
    stores = Counter(n.id for n in ast.walk(tree) if isinstance(n, ast.Name)
                     and isinstance(n.ctx, (ast.Store, ast.Del)))
    values = {}

    def literal(expr):
        if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
            return expr.value
        if isinstance(expr, ast.Name):
            return values.get(expr.id)
        if (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name)
                and expr.func.id == 'Path' and len(expr.args) == 1 and not expr.keywords):
            return literal(expr.args[0])
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Div):
            left, right = literal(expr.left), literal(expr.right)
            if left and right:
                return str(PurePosixPath(left) / right)
        return None

    missing = set()

    def visit(expr):
        if isinstance(expr, (ast.Lambda, ast.IfExp, ast.BoolOp, ast.GeneratorExp,
                             ast.ListComp, ast.DictComp, ast.SetComp)):
            return
        if isinstance(expr, ast.Call):
            fn = expr.func
            raw = None
            if isinstance(fn, ast.Name) and fn.id == 'open' and expr.args:
                raw = literal(expr.args[0])
            elif isinstance(fn, ast.Attribute) and fn.attr in {'open','read_bytes','read_text'}:
                raw = literal(fn.value)
            elif isinstance(fn, ast.Attribute) and fn.attr == 'read_csv' and expr.args:
                raw = literal(expr.args[0])
            if raw:
                path = PurePosixPath(raw)
                if (path.parent == PurePosixPath('/inputs') and str(path) not in paths
                        and path.name not in {'audit.json', 'figure_style.json', 'output_contract.json'}
                        and not path.name.startswith('guidance')):
                    missing.add(str(path))
        for child in ast.iter_child_nodes(expr):
            visit(child)

    try:
        for statement in tree.body:
            if isinstance(statement, ast.Assign):
                visit(statement.value)
                if len(statement.targets) == 1 and isinstance(statement.targets[0], ast.Name):
                    key = statement.targets[0].id
                    if stores[key] == 1:
                        values[key] = literal(statement.value)
            elif isinstance(statement, (ast.Expr, ast.AnnAssign)) and statement.value is not None:
                visit(statement.value)
            elif isinstance(statement, ast.With):
                visit(statement.items[0].context_expr)
    except RecursionError:
        return []
    if not missing:
        return []
    return [f'Unmapped sandbox input {sorted(missing)[0][:160]!r}. '
            f'Use the mounted paths derived from input_id and format: {sorted(paths)[:12]!r}.']
