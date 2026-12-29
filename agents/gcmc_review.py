"""Read-only GCMC submission and executed-model facts for the answer reviewer."""
from pathlib import Path
import re
import shlex

from .gcmc_results import _read
from .report_recovery import _OwnedFiles
from .result_delivery import verified_producer_result
from .workload_context import _read_regular


def _cpu_header(raw, effective):
    """Parse only the generated, single-task CPU template, without running shell."""
    aliases = {'-J':'job', '-p':'partition', '-n':'ntasks', '--cpus-per-task':'cpus_per_task',
               '--nodelist':'nodelist', '--mem':'memory_mb', '-t':'walltime', '-o':'stdout',
               '-e':'stderr', '--exclude':'exclude'}
    fields = {}
    for line in raw.decode('utf-8').splitlines():
        if not line.strip() or line.startswith('#!'):
            continue
        if not line.startswith('#SBATCH '):
            if line.lstrip().startswith('#'):
                raise ValueError('unrecognized scheduler header')
            break
        tokens = shlex.split(line[8:])
        if len(tokens) == 1:
            tokens = tokens[0].split('=', 1)
        if len(tokens) != 2 or tokens[0] not in aliases or aliases[tokens[0]] in fields:
            raise ValueError('unexpected or duplicate CPU submission directive')
        fields[aliases[tokens[0]]] = tokens[1]
    if (fields.get('ntasks') != '1' or not re.fullmatch('[1-9][0-9]*M', fields.get('memory_mb', ''))
            or not re.fullmatch('[1-9][0-9]*', fields.get('cpus_per_task', ''))):
        raise ValueError('missing explicit single-task CPU or memory request')
    requested = dict(partition=fields['partition'], nodelist=fields['nodelist'],
                     cpus_per_task=int(fields['cpus_per_task']), memory_mb=int(fields['memory_mb'][:-1]))
    if any(effective.get(k) != value for k, value in requested.items()):
        raise ValueError('submission directives differ from producer parameters')
    return dict(requested, ntasks=1, explicit_gpu_request=False,
                scope='Saved Slurm script matches submitted parameters. Actual allocation and peak usage are not measured.')


def _framework_charges(header):
    """Read all pseudoatom blocks or leave charge evidence explicitly unknown."""
    import math
    expected = re.findall(r'^Pseudo atoms:[ \t]+([0-9]{1,6})[ \t]*$', header, re.M)
    rows = re.findall(
        r'^Pseudo Atom\[[ \t]*(\d+)\][^\n]*\n[ \t]+Charge=(\S+)[^\n]*\n'
        r'[^\n]*Framework-atom:[ \t]+(yes|no)\b[^\n]*\n', header, re.M)
    if len(expected) != 1 or len(rows) != int(expected[0]) or any(
            int(row[0]) != i for i, row in enumerate(rows)):
        return None
    try:
        charges = [float(value) for _, value, framework in rows if framework == 'yes']
    except ValueError:
        return None
    if not charges or not all(math.isfinite(q) for q in charges):
        return None
    return {'reported_framework_types': len(charges),
            'max_absolute_reported_charge_e': max(map(abs, charges))}


def _model(case, work, root, budget):
    """Only expose model directives and native host after rechecking both hashes."""
    directory = Path(case['case_dir'])
    if not directory.is_relative_to(work) or '..' in directory.parts:
        raise ValueError('unowned native case')
    source, output = case['native_input'], case['data']
    data = Path(output['path'])
    if (source['path'] != str(directory / 'simulation.input')
            or data.parent != directory / 'Output/System_0' or data.suffix != '.data'):
        raise ValueError('native case layout mismatch')
    text, digest = _read_regular(source['path'], limit=1024**2)
    if digest != source['sha256'] or len(text) != source['size']:
        raise ValueError('native input changed after inspection')
    output_text, fact = _read(root, data, budget, limit=1024**2)
    prefix = output_text.split('[bounded native middle omitted]', 1)[0]
    if fact['sha256'] != output['sha256'] or fact['size'] != output['size']:
        raise ValueError('native data changed after inspection')
    def field(label):
        value, = re.findall(r'^[ \t]*'+label+r'[ \t]+([A-Za-z0-9_.+-]{1,96})[ \t]*$',
                            text.decode('utf-8'), re.M)
        return value
    use_charges = field('UseChargesFromCIFFile').lower()
    if use_charges not in ('yes', 'no'):
        raise ValueError('unrecognized framework charge setting')
    host, = re.findall(r'^Hostname:[ \t]+([A-Za-z0-9_.-]{1,253})[ \t]*$', prefix, re.M)
    return dict(framework=field('FrameworkName'), force_field=field('Forcefield'),
                molecule=field(r'Component[ \t]+0[ \t]+MoleculeName'),
                definition=field('MoleculeDefinition'), use_charges_from_cif=use_charges == 'yes',
                framework_charges=_framework_charges(prefix), raspa_reported_host=host,
                native_input_sha256=digest, native_data_sha256=fact['sha256'])


def delivery_evidence(state, step, root, native):
    """Bind optional model and placement evidence to the completed native attempt."""
    node = state['nodes'][step]
    if (node.get('status') != 'succeeded' or not node.get('attempt_id') or not node.get('token')
            or node.get('jobs_confirmed_terminal') is not True or not node.get('tool_returned')
            or not native.get('all_cases_passed') or not 1 <= len(native.get('cases', [])) <= 32):
        raise ValueError('no bounded completed GCMC attempt')
    files = _OwnedFiles(root, {key: state[key] for key in ('username', 'conv_id')})
    try:
        result = verified_producer_result(files, root, step, node)
        work = files.owned(result['work_dir'])
        job = str(result['job_id'])
        if (not job.isdigit() or node.get('job_ids') != [job] or result.get('submitted') is not True
                or native['root'] != str(work) or native['tool'] != node['contract']['tool']):
            raise ValueError('native job or output root mismatch')
        _, producer = files.read(node['result_ref']['evidence_path'])
        script = files.owned(result['script'])
        if script.parent != work or not re.fullmatch(r'submit(?:-[a-f0-9]{32})?\.sh', script.name):
            raise ValueError('unexpected submission script')
        raw, sha = _read_regular(script, limit=1024**2)
        request = _cpu_header(raw, node.get('effective_arguments') or node['contract']['arguments'])
        budget = {'bytes': 0, 'max_bytes': 256*1024**2}
        models = [_model(case, work, root, budget) for case in native['cases']]
        return dict(job_id=job, submitted_request=request, models=models,
                    script=dict(path=str(script), sha256=sha), producer=producer,
                    scope='RASPA host comes from the native output. Charge flag refers to CIF input only.')
    finally:
        files.close()
