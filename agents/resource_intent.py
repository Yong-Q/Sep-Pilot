"""Conservative resource controls derived only from authenticated goal text.

Model tool arguments are never evidence of a user limit. Unrecognized phrasing
does not create a limit. The original directive digest remains auditable.
"""
import hashlib
import re

_TOOLS = {'run_cdft': r'cDFT', 'run_md_optimize': r'(?<![a-z])MD(?![a-z])|LAMMPS|分子动力学|NPT',
          'run_gcmc_batch': r'GCMC|蒙特卡洛', 'run_gcmc_isotherm': r'GCMC|蒙特卡洛',
          'run_string_tst': r'String|TST', 'run_pore_analysis': r'Zeo|孔隙'}
_CONTROL = r'(?:只用|仅用|固定(?:使用|为|用)?|必须使用|使用|不超过|最多(?:使用|用)?|至多(?:使用|用)?|改为|改成|调整为|调整到|设为|设置为|用|\buse(?:\s+exactly)?\s+|\bat most\s+|\bup to\s+)'


_NODE = r'(?:node|gpu)[a-z0-9_-]*\d(?![a-z0-9_.-])'
_EXCLUDE = re.compile(
    r'(?:避开|排除|跳过|不要使用|不要用|禁止使用|禁止用|不使用|别用|\bavoid\b|\bexclude\b|\bdo not use\b)'
    r'\s*(?:节点|nodes?\s+)?\s*'
    rf'({_NODE}(?:\s*(?:和|与|及|、|,|，|\band\b)\s*{_NODE})*)', re.I)
_PARTITION = re.compile(
    r'(?:只使用|只用|使用|限定|指定|固定在|提交到|提交至|调度到|运行在|(?:批准|授权)(?:提交|运行)?在|(?<!限)限(?=\s)|\buse\s+)'
    r'\s*(?:可用的?|空闲的?)?\s*(?:Slurm\s+)?([a-z][a-z0-9_.-]*)\s*(?:分区|\bpartition\b)', re.I)


def placement_view(snapshot, request, step_id):
    """Restrict one step to its authenticated choices without mutating evidence."""
    pins = request.get('resource_pins', {}).get(step_id, {})
    if not isinstance(pins, dict) or set(pins) - {'nodelist', 'partition', 'excluded_nodes'}:
        raise ValueError('invalid pin keys')
    for values in pins.values():
        if not isinstance(values, list) or not values or any(
                not isinstance(v, str) or not re.fullmatch('[A-Za-z0-9_.-]+', v) for v in values):
            raise ValueError('invalid pin values')
    if not pins or not snapshot:
        return snapshot
    excluded = set(pins.get('excluded_nodes', ()))
    nodes = {}
    for name, item in snapshot.get('nodes', {}).items():
        if name in excluded or (pins.get('nodelist') and name not in pins['nodelist']):
            continue
        if pins.get('partition'):
            parts = [part for part in item.get('partitions', []) if part in pins['partition']]
            if not parts:
                continue
            item = {**item, 'partitions': parts}
        nodes[name] = item
    return {**snapshot, 'nodes': nodes}


def _scoped_clauses(message):
    def tools(text):
        return {name for name, pattern in _TOOLS.items() if re.search(pattern, text, re.I)}
    for sentence in re.split(r'[。；;\n]', message):
        scope = tools(sentence)
        # Keep the commas inside a host list together.
        for clause in re.split(r'[，,](?!\s*' + _NODE + ')', sentence, flags=re.I):
            yield clause, tools(clause) or (scope if len(scope) == 1 else set())


def resource_intent(goal, nodes):
    """Return step-scoped hard controls; no model-supplied provenance accepted.

    Explicit numeric CPU/RAM controls and explicit node/partition restrictions
    are supported. A later automatic-CPU directive releases an old CPU limit.
    Ambiguous suggestions and questions do not establish a hard constraint.
    """
    from .goal_contract import _is_automated_message
    messages = list(getattr(goal, 'directives', []) or [])
    original = getattr(goal, 'original_goal', '')
    if original and (not messages or messages[0] != original):
        messages.insert(0, original)
    numeric, pins = {}, {}
    for index, message in enumerate(messages):
        if not isinstance(message, str) or _is_automated_message(message):
            continue
        basis = 'authenticated_goal:' + str(index) + ':' + hashlib.sha256(message.encode()).hexdigest()
        # Inherit a tool qualifier only within the same sentence. A global
        # placement directive should also reach ML steps when the next
        # sentence happens to mention Zeo++ labels.
        for clause, scope in _scoped_clauses(message):
            targets = [n['step_id'] for n in nodes if not scope or n.get('tool') in scope]
            if not re.search(r'为什么|为何|怎么|是否|[？?]|\b(?:why|should)\b|不要避开|不要排除|不必排除|无需避开|尽量|建议|倾向', clause, re.I):
                for match in _EXCLUDE.finditer(clause):
                    excluded = re.findall(_NODE, match[1], re.I)
                    for step in targets:
                        pin = pins.setdefault(step, {})
                        pin['excluded_nodes'] = sorted(set(pin.get('excluded_nodes', []) + excluded))
            if re.search(r'不要|不用|不是|不使用|不需要|禁止|不准|不应|为什么|为何|怎么|是否|[？?]|\b(?:why|should|do not|don.t)\b', clause, re.I):
                continue
            if not re.search(r'优先|尽量|建议|倾向|可以|可选|\bprefer\b|\bmaybe\b', clause, re.I):
                partition = _PARTITION.search(clause)
                if partition:
                    # The scheduler may rank nodes only within the named placement.
                    hosts = re.match(r'\s*(?:的\s*)?(' + _NODE + r'(?:\s*(?:或者|或|、|\bor\b)\s*' +
                                     _NODE + r')*)', clause[partition.end():], re.I)
                    for step in targets:
                        pins.setdefault(step, {})['partition'] = [partition[1]]
                        if hosts:
                            pins[step]['nodelist'] = re.findall(_NODE, hosts[1], re.I)
            if re.search(r'(?:核数|CPU|并行数|资源).{0,12}自动|(?:自动|智能(?:化)?)调度', clause, re.I):
                for key in list(numeric):
                    if key[0] in targets and key[1] in {'cpus','workers'}:
                        numeric.pop(key)
            # A job-scoped CPU/RAM tuple is a directive even without the
            # word 'memory'. Do not interpret file or per-core sizes as RAM.
            job_control = r'(?:' + _CONTROL + r'|每(?:个|项)?作业|单(?:个)?作业|每(?:个|项)?任务)'
            cpu = re.search(job_control + r'\s*(\d+)\s*(?:个\s*)?(?:核|CPUs?|cores?|MPI\s*(?:进程|ranks?))(?![a-z])', clause, re.I)
            if cpu and re.search(r'建议|尽量|倾向|可选|可以|\b(?:prefer|maybe)\b', clause, re.I):
                cpu = None
            if cpu:
                kind = 'max' if re.search(r'最多|至多|不超过|上限|at most|up to', clause, re.I) else 'exact'
                for step in targets:
                    for key in list(numeric):
                        if key[:2] == (step,'cpus'):
                            numeric.pop(key)
                    numeric[step,'cpus',kind] = {'step_id':step,'source':'user','field':'cpus',
                        'kind':kind,'value':int(cpu[1]),'basis':basis}
            memory = re.search(r'(?:(?:内存|RAM|memory)\s*(?:最多|至多|不超过|上限|为|:|：|=)?\s*|'
                               + _CONTROL + r'\s*)(\d+(?:\.\d+)?)\s*(GiB|GB|MiB|MB)', clause, re.I)
            if not re.search(r'内存|RAM|memory', clause, re.I):
                memory = None
                if cpu:
                    memory = re.match(
                        r'(?:\s*[、+/]\s*|\s+)(\d+(?:\.\d+)?)\s*(GiB|GB|MiB|MB)'
                        r'(?=\s*(?:$|[、。；]|[（(]|提交|运行|执行))', clause[cpu.end():], re.I)
            if memory:
                kind = 'max' if re.search(r'最多|至多|不超过|上限|at most|up to', clause, re.I) else 'exact'
                scale = 1024 if memory[2].lower() in {'gib','gb'} else 1
                value = float(memory[1])*scale
                if value.is_integer():
                    for step in targets:
                        for key in list(numeric):
                            if key[:2] == (step,'memory_mb'):
                                numeric.pop(key)
                        numeric[step,'memory_mb',kind] = {'step_id':step,'source':'user',
                            'field':'memory_mb','kind':kind,'value':int(value),'basis':basis}
            for field, marker in (('nodelist',r'节点|nodes?'),('partition',r'分区|partition')):
                match = re.search(r'(?:限定|指定|只(?:能)?(?:使用|用)|固定(?:使用|为)?|必须使用)\s*(?:在|到)?\s*'
                                  + r'(?:'+marker+r')\s*[:：=]?\s*([a-z][a-z0-9_-]*(?:(?:或|或者|、|\s+or\s+|\s*,\s*)[a-z][a-z0-9_-]*)*)', clause,re.I)
                if match:
                    values = re.split(r'或者|或|、|\s+or\s+|\s*,\s*',match[1],flags=re.I)
                    for step in targets:
                        pins.setdefault(step,{})[field] = values
    return {'resource_constraints':list(numeric.values()), 'resource_pins':pins}
