"""Recognize a named existing adsorption table joined to a new pore calculation."""
import csv
import io
import json
from itertools import islice
from pathlib import Path
import re

from .goal_contract import (_QUOTED, _without_locations, explicitly_authorizes_execution, extract_gases,
                            extract_method)
from .workload_context import _read_regular


def supplied_gas_join(goal, nodes, root):
    """No new gas simulation. The existing gas/method constraints remain pinned.

    Only for an explicitly requested initial pore job plus local CSV analysis.
    Ambiguity keeps the normal approval path. Never infer user intent from the
    model's script, and never treat a filename alone as evidence of gas coverage.
    """
    return not goal.approved_nodes and bool(_supplied_gas_plan(goal, nodes, root))


def _supplied_gas_plan(goal, nodes, root):
    if (not goal.execution_authorized or goal.execution_mode != 'workflow'
            or goal.version != 1 or not goal.gases
            or not 2 <= len(nodes) <= 10 or not explicitly_authorizes_execution(goal.original_goal)):
        return False
    text = _QUOTED.sub(' ', _without_locations(goal.original_goal))
    if (not re.search(r'(?:用|采用|执行|运行)\s*Zeo\+\+|(?:计算|分析)\s*(?:孔结构|孔径|孔口|比表面积)|'
                      r'\b(?:run|use|using)\s+Zeo\+\+|\bcompute\s+pore\b', text, re.I)
            or not re.search(r'关联|合并|联结|结合|对比|比较|\b(?:join|merge|combine|compare)\b', text, re.I)
            or re.search(r'重算|再算|重新|追加计算|补算|禁止|暂停|不要|确认|\b(?:rerun|recompute|resimulate|pause|confirm|not)\b', text, re.I)):
        return False
    try:
        pore, = [n for n in nodes if n['tool'] == 'run_pore_analysis']
        join, = [n for n in nodes if n['tool'] == 'run_analysis_sandbox']
        args = join['arguments']
        inputs = args['input_files']
        pore_csv = pore['arguments']['output_csv']
        # Optional read-back checks must point at a declared producer
        # output, with no writes or additional scientific work.
        producers = {pore['step_id']: pore['expected_outputs'], join['step_id']: join['expected_outputs']}
        parents = {pore['step_id']}
        for node in nodes:
            if node is pore or node is join:
                continue
            if node['tool'] != 'read_file' or node.get('expected_outputs'):
                return False
            parent, = node['depends_on']
            if node['arguments']['path'] not in producers[parent]:
                return False
            index = producers[parent].index(node['arguments']['path'])
            if node.get('input_bindings') and node['input_bindings'] != {
                    'path': {'step_id': parent, 'output_index': index}}:
                return False
            if parent == pore['step_id']:
                parents.add(node['step_id'])
        if (pore.get('depends_on') or pore['step_id'] not in join['depends_on']
                or not set(join['depends_on']) <= parents
                or args.get('network_access') is not False or len(inputs) != 2
                or not all(item['format'] == 'csv' for item in inputs)
                or pore_csv not in pore['expected_outputs']
                or not any(item['path'] == pore_csv for item in inputs)):
            return False
        path, = [Path(item['path']) for item in inputs if item['path'] != pore_csv]
        if not path.is_relative_to(root) or path.suffix.lower() != '.csv':
            return False
        # Require a user-named data source in the same clause as the explicit
        # historical qualifier. A separate compute request is never omitted.
        clauses = re.split(r'[。；;，,!?！？\n]|\.(?=\s|$)', text)
        evidence, = [c for c in clauses if re.search(
            r'(?<![a-zA-Z0-9_.-])' + re.escape(path.name) + r'(?![a-zA-Z0-9_.-])', c) and re.search(
            r'既有|已有|现有|已完成|提供的|\b(?:existing|provided|previous|measured)\b', c, re.I)]
        if (re.search(r'计算|运行|提交|模拟|\b(?:calculate|run|execute|submit|simulate)\b', evidence, re.I)
                or not extract_method(evidence)
                or extract_method(' '.join(c for c in clauses if c != evidence))):
            return False
        for clause in clauses:
            if (clause != evidence and extract_gases(clause) and re.search(
                    r'算|模拟|执行|提交|运行|\b(?:compute|run|simulate|calculate|submit)\b', clause, re.I)):
                return False
        raw, checksum = _read_regular(path, limit=2 * 1024 * 1024)
        reader = csv.reader(io.StringIO(raw.decode('utf-8-sig')), strict=True)
        header, row = islice(reader, 2)
        if (not 1 <= len(header) <= 128 or len(header) != len(set(header))
                or any(not c or len(c) > 160 for c in header)
                or len(row) != len(header) or not all(row)):
            return False
        species = set().union(*(extract_gases(column) for column in header))
        if species != set(goal.gases):
            return False
        return dict(path=str(path), sha256=checksum, header=header)
    except (OSError, ValueError, TypeError, KeyError, csv.Error):
        return False


def existing_join_receipt(goal, runtime, existing, step):
    """Bind the previously approved static table and all pending readbacks."""
    from .workflow_patch import execution_contract

    if not getattr(goal, 'original_goal', None):
        return None
    try:
        approved = {n['step_id']: n for n in goal.approved_nodes}
        join = approved[step]
        if join['tool'] != 'run_analysis_sandbox':
            return None
        output = Path(join['arguments']['output_dir'])
        root, = [p for p in output.parents if p.name == runtime['conv_id']
                 and p.parent.name == runtime['username'] and p.parent.parent.name == 'runs']
        evidence = _supplied_gas_plan(goal, goal.approved_nodes, root)
        if not evidence:
            return None
        steps = {n['step_id']: n for n in existing}
        if set(approved) != set(runtime['nodes']):
            return None
        readers = []
        def encode(node):
            return json.dumps(execution_contract(node), sort_keys=True, allow_nan=False)

        for key, node in approved.items():
            current = runtime['nodes'][key]
            if encode(node) != encode(steps[key]) or encode(node) != encode(current['contract']):
                return None
            if node['tool'] == 'read_file':
                if any(n['status'] != 'pending' or any(n.get(field) for field in (
                        'token','started_at','attempt_id','job_ids','attempt_history','result_ref'))
                       for n in (steps[key], current)):
                    return None
                readers.append(key)
        return dict(evidence, readers=sorted(readers))
    except (ValueError, TypeError, KeyError, OSError, AttributeError, csv.Error):
        return None
