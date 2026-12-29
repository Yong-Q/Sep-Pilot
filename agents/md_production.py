"""Bounded endpoint facts from one native, stage-delimited LAMMPS run."""
import json
import math
from pathlib import Path

from .md_result_facts import parse_md_thermo


def production_summary(raw, *, include_samples=False):
    """Return no estimate for incomplete, repeated or mixed-stage records."""
    history = parse_md_thermo(raw)
    stages = [s for s in history['stage_markers'] if s['name'] == 'production']
    if (len(stages) != 1 or stages[0]['errors'] or not stages[0]['end']
            or len(stages[0]['block_ids']) != 1 or history['errors']):
        return None
    block, = [b for b in history['blocks'] if b['id'] in stages[0]['block_ids']]
    if (not block['complete'] or block['kind'] != 'run' or len(block['tables']) != 1
            or not block['native_steps'] or not block['native_mpi_tasks']):
        return None
    table = block['tables'][0]
    columns = table['headers']
    rows = table['rows']
    if not table['step_monotonic'] or len(rows) < 2:
        return None
    step = columns.index('Step')
    steps = [row['values'][step] for row in rows]
    if (any(b <= a for a, b in zip(steps, steps[1:]))
            or steps[-1] - steps[0] != block['native_steps']):
        return None

    def endpoint(row):
        return {'line': row['source']['line'], 'line_sha256': row['source']['line_sha256'],
                'values': dict(zip(columns, row['values']))}

    result = {key: block[key] for key in ('id', 'native_steps', 'native_mpi_tasks', 'unit_style')}
    result.update(source_sha256=history['source_sha256'], column_units=table['column_units'],
                  sample_count=len(rows), first=endpoint(rows[0]), last=endpoint(rows[-1]),
                  loop_summary_line=block['loop_summaries'][0]['source']['line'],
                  convergence='unknown', scientific_acceptance=False)
    # Small production runs can support many different downstream analyses.
    # Store all observed numeric values for small runs only. Reconstruct
    # them from verified log bytes when reviewing archived endpoint dossiers.
    if include_samples and len(rows) <= 64 and len(columns) <= 32:
        samples = {
            'headers': list(columns),
            'values': [row['values'] for row in rows],
            'lines': [row['source']['line'] for row in rows],
            'line_sha256': [row['source']['line_sha256'] for row in rows],
            'complete': True,
            'scope': 'All printed production samples in native order, including both endpoints. '
                     'Interval lengths may vary. No interpolated steps or independent replicates.',
        }
        if len(json.dumps(samples, allow_nan=False, separators=(',', ':'))) <= 16384:
            result['production_samples'] = samples
    # These are extrema of the finite sampled rows, not extrema of every
    # integration timestep or evidence of equilibration. Retain the first
    # occurrence of each extremum and its original solver line.
    statistics = {}
    for name in ('Temp', 'Volume', 'Press', 'PotEng', 'KinEng', 'TotEng'):
        if name not in columns:
            continue
        index = columns.index(name)
        values = [r['values'][index] for r in rows]
        imin = min(range(len(values)), key=values.__getitem__)
        imax = max(range(len(values)), key=values.__getitem__)
        span = values[imax] - values[imin]
        statistics[name] = dict(
            minimum=values[imin], minimum_step=steps[imin], minimum_line=rows[imin]['source']['line'],
            maximum=values[imax], maximum_step=steps[imax], maximum_line=rows[imax]['source']['line'],
            range=span if math.isfinite(span) else None,
            nondecreasing=all(a <= b for a, b in zip(values, values[1:])),
            nonincreasing=all(a >= b for a, b in zip(values, values[1:])))
    result['sample_statistics'] = statistics
    result['statistics_scope'] = 'Production records only. First occurrence for ties. No unsampled values inferred.'
    if 'Volume' in columns:
        volumes = [row['values'][columns.index('Volume')] for row in rows]
        if min(volumes) > 0:
            change = (volumes[-1] - volumes[0]) / volumes[0] * 100
            if math.isfinite(change):
                result['volume_change_percent'] = change
    return result


def review_md_samples(root, node, facts):
    """Rehydrate a bounded production trace only from its exact owned log.

    Historical dossiers stay unchanged. A changed, ambiguous or oversized
    input cannot contribute new evidence to an answer.
    """
    from .ml_dataset import read_owned

    try:
        native = facts['md_native']
        sample = native['production_thermo']
        if (native['mode'] != 'md' or not 2 <= sample['sample_count'] <= 64
                or node['contract']['tool'] != 'run_md_optimize'):
            return facts
        artifact = native['artifacts']['solver.log']
        work = Path(node['result']['work_dir'])
        log = work / 'solver.log'
        if (not work.is_absolute() or not work.is_relative_to(root)
                or native['result_dir'] != str(work) or artifact['path'] != str(log)
                or artifact['sha256'] != sample['source_sha256']
                or not 0 < artifact['bytes'] <= 4_000_000):
            return facts
        raw, source = read_owned(root, log, limit=4_000_000)
        if source['sha256'] != artifact['sha256'] or len(raw) != artifact['bytes']:
            return facts
        current = production_summary(raw, include_samples=True)
        if not current:
            return facts
        series = current.pop('production_samples', None)
        if (not series or not all(sample.get(key) == current[key] for key in
                ('source_sha256', 'id', 'sample_count', 'column_units', 'first', 'last',
                 'native_mpi_tasks', 'native_steps', 'unit_style', 'loop_summary_line'))):
            return facts
        return dict(facts, md_native=dict(native, production_thermo=dict(sample, production_samples=series)))
    except (KeyError, TypeError, ValueError, OSError, IndexError, AttributeError, OverflowError):
        return facts


def completed_md_placement(root, node, facts):
    """Only a terminal owned observation may attest to actual placement."""
    import re
    from .job_watch import get_watch

    try:
        job_id, = node['job_ids']
        record = get_watch().get(str(job_id))
        work = Path(node['result']['work_dir'])
        if (not record or not work.is_absolute() or not work.is_relative_to(root)
                or not node.get('attempt_id') or not node.get('recovery_key')
                or str(node['result']['job_id']) != str(job_id)
                or str(record['job_id']) != str(job_id) or record['tool'] != 'run_md_optimize'
                or node['contract']['tool'] != record['tool']
                or (record['username'], record['conv_id']) != (root.parent.name, root.name)
                or any(record[k] != node[k] for k in ('attempt_id', 'recovery_key'))
                or record['work_dir'] != str(work) or facts['md_native']['result_dir'] != str(work)
                or not node.get('jobs_confirmed_terminal')
                or record['state'] != 'COMPLETED' or record['terminal'] is not True
                or record['failed'] is not False
                or not re.fullmatch(r'[A-Za-z0-9_.-]{1,128}', record['node'])):
            return None
        return dict(job_id=str(job_id), scheduler_status=record['state'], reported_node=record['node'],
                    source='owned_terminal_job_watch', scope='Placement only. No measured memory usage.')
    except (KeyError, TypeError, ValueError, OSError, AttributeError):
        return None


def md_delivery_context(root, node, facts):
    """Separate submitted conditions, observed MPI work and scheduler placement."""
    import shlex
    from .ml_dataset import read_owned
    from .slurm_evidence import cpu_request

    placement = completed_md_placement(root, node, facts)
    if not placement:
        return None
    try:
        work = Path(node['result']['work_dir'])
        native = facts['md_native']
        def bound(name):
            expected = native['artifacts'][name]
            file = work / name
            if expected['path'] != str(file) or not 0 < expected['bytes'] <= 256 * 1024:
                raise ValueError('invalid MD source')
            raw, source = read_owned(root, file, limit=256 * 1024)
            if source['sha256'] != expected['sha256'] or len(raw) != expected['bytes']:
                raise ValueError('MD source changed')
            return raw

        if node['result']['script'] != str(work / 'submit.sh'):
            return placement
        script = bound('submit.sh')
        result = json.loads(bound('md_result.json'))
        command, = [shlex.split(line) for line in script.decode().splitlines() if '--parameters' in line]
        if (len(command) != 5 or Path(command[1]).name != 'md_runtime.py'
                or command[2:4] != ['--publish-result', '--parameters']):
            return placement
        params = json.loads(command[-1])
        allocation = node['resource_allocation']
        request = cpu_request(script, dict(allocation, cpus_per_task=allocation['cpus']))
        effective = node.get('effective_arguments') or node['contract']['arguments']
        cif = Path(params['cif_path'])
        thermostat = native['production_thermo']
        fields = ('cutoff', 'temperature', 'pressure', 'timestep', 'force_field', 'mode',
                  'warmup_steps', 'equilibration_steps', 'production_steps', 'cif_path')
        if (not cif.is_absolute() or not cif.is_relative_to(root) or '..' in cif.parts
                or result['cif_name'] != cif.stem or result['work_dir'] != str(work)
                or params['mode'] != 'md' or params['output_dir'] != str(work)
                or any(effective.get(k) != params[k] for k in fields)
                or result['success'] is not True or result['stage_budget_completed'] is not True
                or thermostat['native_mpi_tasks'] != params['n_procs']
                or thermostat['native_steps'] != params['production_steps']):
            return placement
        steps = {key: params[key + '_steps'] for key in ('warmup', 'equilibration', 'production')}
        if any(type(n) is not int or n < 0 for n in steps.values()):
            return placement
        steps['total'] = sum(steps.values())
        if result['actual_steps'] != steps:
            return placement
        durations = result.get('stage_seconds')
        if isinstance(durations, dict):
            from .md_latency import record
            measured = {k: v for k, v in durations.items()
                        if k in {'mpi_preflight', 'interface', 'solver', 'conversion'}
                        and type(v) in (int, float) and 0 <= v <= 86400}
            placement = dict(placement, adapter_stage_seconds=measured)
            if root.parent.parent.name == 'runs':
                record(root.parent.parent.parent, placement, measured)
        return dict(placement, submitted_resources=request,
                    submitted_parameters={k:params[k] for k in fields}, actual_steps=steps,
                    parameter_scope='Submitted adapter arguments and completed stage counts. '
                                    'The CIF path alone does not prove its historical contents.')
    except (KeyError, ValueError, TypeError, OSError, IndexError, AttributeError, OverflowError):
        return placement


def inspect_owned_production(root, state, step, goal, binding):
    """Inspect one current MD attempt without granting finish or retry authority."""
    from .answer_delivery import sources_unchanged, source_references
    from .report_recovery import _OwnedFiles, _same
    from .result_delivery import verified_producer_result
    from .scientific_review import native_result_sources
    from .workflow_patch import execution_contract

    node = state['nodes'][step]
    contract = node['contract']
    approved = [n for n in goal.get('approved_nodes', []) if n.get('step_id') == step]
    original = [n for n in state['goal_contract'].get('approved_nodes', []) if n.get('step_id') == step]
    if (root.parent.name != state['username'] or root.name != state['conv_id']
            or len(approved) != 1 or len(original) != 1
            or not _same(execution_contract(approved[0]), execution_contract(contract))
            or not _same(execution_contract(original[0]), execution_contract(contract))
            or goal.get('approved_plan_version') != state['plan_version']
            or state['goal_contract'].get('approved_plan_version') != state['plan_version']
            or state['goal_contract'].get('version') != goal.get('version')):
        raise ValueError('MD result is not bound to the current approved plan')
    receipt = dict(step_id=step, read_only=True, executed=False, no_resubmission=True,
                   node_status=node.get('status'), job_ids=node.get('job_ids') or [],
                   scientific_acceptance_unchanged=True)
    if node.get('status') != 'succeeded':
        return dict(receipt, status='not_ready')
    ledger = binding['ledger']
    job, = receipt['job_ids']
    watched = binding['jobs'].get(str(job)) or {}
    owner = {k:state[k] for k in ('username', 'conv_id')}
    work = node['result'].get('work_dir')
    if (not node.get('token') or not node.get('attempt_id') or not node.get('recovery_key')
            or node.get('jobs_confirmed_terminal') is not True or node.get('tool_returned') is not True
            or node.get('validation_dossier', {}).get('verdict') != 'pass'
            or not work or not Path(work).is_relative_to(root) or '..' in Path(work).parts
            or any(watched.get(k) != v for k,v in owner.items())
            or str(watched.get('job_id')) != str(job) or watched.get('tool') != contract['tool']
            or watched.get('work_dir') != work or watched.get('terminal') is not True
            or watched.get('failed') is not False or watched.get('state') != 'COMPLETED'
            or any(node[k] != watched.get(k) for k in ('attempt_id', 'recovery_key'))
            or ledger.get('status') != 'completed' or ledger.get('tool') != contract['tool']
            or ledger.get('attempt_id') != node['attempt_id'] or ledger.get('job_ids') != [job]
            or not _same(ledger.get('params'), node.get('effective_arguments') or contract['arguments'])
            or not _same(ledger.get('last_result'), node.get('result'))):
        raise ValueError('missing matched terminal MD attempt')
    files = _OwnedFiles(root, owner)
    try:
        actual = verified_producer_result(files, root, step, node)
        if str(actual.get('job_id')) != str(job) or actual.get('submitted') is not True:
            raise ValueError('MD producer differs from the completed job')
    finally:
        files.close()
    sources = native_result_sources(state, root/'evidence', selected_steps={step})
    source, = sources
    facts = source['method_facts'].get('md_native') or {}
    if (not facts.get('production_thermo') or facts.get('result_dir') != work
            or not sources_unchanged(source_references(dict(payload=dict(native_result_sources=sources))))):
        raise ValueError('MD evidence is incomplete or changed')
    placement = source.get('controller_evidence') or {}
    if placement and placement.get('reported_node') != watched.get('node'):
        raise ValueError('observed MD placement differs from the current job')
    return dict(receipt, status='inspected', method_facts=source['method_facts'],
                controller_evidence=placement,
                evidence_call_id=source['call_id'])
