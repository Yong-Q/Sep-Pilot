"""Read bound Slurm submission and completion evidence without scheduler calls."""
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

def terminal_observation(root, node):
    """Return only an exact owned job-level exit receipt. Never infer one from success."""
    from .job_watch import get_watch

    try:
        if (not node.get('jobs_confirmed_terminal') or not node.get('attempt_id')
                or not node.get('recovery_key') or len(node.get('job_ids', [])) != 1):
            return None
        job_id = str(node['job_ids'][0])
        result = node['result']
        if not isinstance(result, dict) or str(result.get('job_id')) != job_id:
            return None
        job = get_watch().get(job_id)
        if (not job or job['job_id'] != job_id or job['state'] != 'COMPLETED'
                or job['terminal'] is not True or job['failed'] is not False
                or (job['username'], job['conv_id']) != (root.parent.name, root.name)
                or job['tool'] != node['contract']['tool']
                or not job['work_dir'] or job['work_dir'] != result['work_dir']):
            return None
        proof = job['scheduler_exit']
        if (proof['source'] != 'scontrol' or proof['status'] != job['state']
                or proof['job_id'] != job_id or proof['host'] != (job.get('scheduler_host') or 'local')
                or any(proof[k] != node[k] or job[k] != node[k] for k in ('attempt_id', 'recovery_key'))
                or not re.fullmatch(r'[0-9]{1,5}:[0-9]{1,3}', proof['exit_code'])):
            return None
        return dict(job_id=job_id, status=job['state'], exit_code=proof['exit_code'],
                    source='scontrol', scope='Slurm job ExitCode only. Material processes have separate receipts.')
    except (KeyError, TypeError, ValueError, OSError, AttributeError, IndexError):
        return None
