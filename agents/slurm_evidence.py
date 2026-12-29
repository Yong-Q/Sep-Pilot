"""Strictly parse a saved CPU-only Slurm submission without executing it."""
import re
import shlex


def cpu_request(raw, effective):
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
