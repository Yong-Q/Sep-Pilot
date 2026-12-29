"""Reconcile Zeo++ summary rows against the attempt's own raw output."""
import csv
import io
import hashlib
import re
import math
from pathlib import Path

from .ml_dataset import read_owned
from .pore_schema import COLUMNS_BY_MODE


def _dispatch_evidence(root, work, arguments, result, diameters):
    """Check the tool-generated command and its completion marker on this attempt."""
    if 'zeo_command_sha256' not in result:
        return {}  # Legacy dossiers must stay exactly reproducible.
    path = Path(result['script'])
    if path.parent != work:
        raise ValueError('Zeo++ script outside its attempt')
    script, source = read_owned(root, path, limit=2*1024**2)
    marker, done = read_owned(root, work/'job.done', limit=128)
    if not result.get('job_id') or marker.decode().strip() != str(result['job_id']):
        raise ValueError('Zeo++ completion marker differs from submitted job')
    # render_sbatch_script appends the command after the scheduler preamble.
    _, separator, body = script.partition(b'\n\n#!/bin/bash\n')
    command = b'#!/bin/bash\n' + body.removesuffix(b'\n')
    if not separator or hashlib.sha256(command).hexdigest() != result['zeo_command_sha256']:
        raise ValueError('Zeo++ submission command changed')
    text = command.decode()
    flags = '-ha -res'
    evidence = dict(high_accuracy=True, job_id=str(result['job_id']),
                    submitted_script=source, completion_marker=done)
    if not diameters:
        probes = re.findall(r'^PROBE="([^"]+)"$', text, re.M)
        samples = re.findall(r'^NSAMP="([0-9]+)"$', text, re.M)
        if (len(probes) != 1 or float(probes[0]) != arguments.get('probe_radius', 1.525)
                or samples != [str(arguments.get('n_samples', 5000))]):
            raise ValueError('Zeo++ submitted sampling conditions differ from plan')
        flags += ' -sa "$PROBE" "$PROBE" "$NSAMP"'
        if arguments.get("properties", "all") == "all":
            flags += ' -volpo "$PROBE" "$PROBE" "$NSAMP"'
        evidence['channel_radius_A'] = float(probes[0])
    invocations = [line.strip() for line in text.splitlines() if '"$ZEO"' in line]
    expected = '( cd "$d" && "$ZEO" ' + flags + ' "${stem}.cif" > zeopp.log 2>&1 )'
    if invocations != [expected]:
        raise ValueError('Zeo++ command flags differ from selected analysis')
    return dict(dispatch=evidence)


def inspect_pore(root, work, arguments, result):
    root, work = Path(root), Path(work)
    properties = arguments.get('properties','all')
    if properties not in COLUMNS_BY_MODE or result.get('properties','all') != properties:
        raise ValueError('Zeo++ property selection differs from dispatch')
    diameters = properties == 'diameters'
    if properties == 'surface' and not result.get('zeo_command_sha256'):
        raise ValueError('Surface sampling requires a bound Zeo++ command')
    suffixes = {'diameters': ('res',), 'surface': ('res', 'sa'), 'all': ('res', 'sa', 'volpo')}[properties]
    path = Path(arguments['output_csv'])
    if not path.is_absolute() or str(path) != result.get('output_csv') or str(work) != result.get('work_dir'):
        raise ValueError('Zeo++ CSV or attempt directory differs from dispatch')
    # A completed allocation can still hold NFS write delegations.
    # Start the CSV and raw-file recalls together for small batches. Never
    # use directory names as material evidence, or follow a directory link.
    from .workload_budget import _owned_fd, recall_observations
    import os
    paths = [path]
    if 'zeo_command_sha256' in result:
        # The last writer on a compute node is often the completion marker.
        # Ask for its lease at the same time as the native observations.
        paths.extend((work / 'job.done', work / 'submit.sh'))
    if 0 < result['n_mofs'] <= 128:
        directory = work / 'output'
        try:
            fd = _owned_fd(root, directory, directory=True)
        except FileNotFoundError:
            pass
        else:
            try:
                with os.scandir(fd) as entries:
                    for index, entry in enumerate(entries):
                        if index >= 128:
                            break
                        if entry.is_dir(follow_symlinks=False):
                            paths.extend(directory / entry.name / (entry.name + '.' + suffix)
                                         for suffix in suffixes)
            finally:
                os.close(fd)
    recall_observations(root, paths)
    data, source = read_owned(root, path, limit=2*1024**2)
    rows = list(csv.DictReader(io.StringIO(data.decode('utf-8'))))
    count = result['n_mofs']
    if not rows or not 1 <= len(rows) <= count <= 10000:
        raise ValueError('Unexpected number of Zeo++ results')
    seen = set()
    raw_sources = []
    for row in rows:
        name = row['cif_name']
        if not name or Path(name).name != name or name in {'.', '..'} or name in seen:
            raise ValueError('Invalid or duplicate Zeo++ material')
        seen.add(name)
        if properties != 'all' and set(row) != set(COLUMNS_BY_MODE[properties]):
            raise ValueError('Unexpected columns in selected Zeo++ result')
        for suffix, fields in [('res', {'di_A':1, 'df_A':2, 'dif_A':3}),
                               ('sa', {'density_g_cm3':5, 'vsa_m2_cm3':9, 'gsa_m2_g':11}),
                               ('volpo', {'void_fraction':9, 'pore_vol_cm3_g':11})]:
            if suffix not in suffixes:
                continue
            raw, fact = read_owned(root, work/'output'/name/(name+'.'+suffix), limit=1024**2)
            lines = raw.decode().splitlines()
            parts = lines[0].split()
            if suffix == 'volpo':
                conditions = [line.split() for line in lines if line.startswith('PROBE_OCCUPIABLE___RESULT:')]
                if (len(conditions) != 1 or int(conditions[0][4]) != arguments.get('n_samples', 5000)
                        or not math.isclose(float(conditions[0][3]), arguments.get('probe_radius', 1.525),
                                            rel_tol=5e-6)):
                    raise ValueError(f'Zeo++ {name} probe radius or sample count differs from plan')
            for field, index in fields.items():
                value = float(parts[index])
                if not math.isfinite(value) or value < 0 or float(row[field]) not in (value, float(f'{value:.4f}')):
                    raise ValueError(f'Zeo++ {name} {field} does not match raw output')
            raw_sources.append(fact)
    return dict(**_dispatch_evidence(root, work, arguments, result, diameters),
                source=source, raw_sources=raw_sources if len(rows)<=24 else [],
                attempted=count, completed=len(rows), rows=rows[:24], omitted=len(rows[24:]),
                probe_radius_A=None if diameters else arguments.get('probe_radius', 1.525),
                n_samples=None if diameters else arguments.get('n_samples',5000))


def submission_evidence(root, node, facts):
    """Expose the exact approved request even for a job retained across an edit."""
    from .slurm_evidence import cpu_request
    try:
        dispatch = facts['dispatch']
        job, = node['job_ids']
        expected = dispatch['submitted_script']
        raw, source = read_owned(root, Path(expected['path']), limit=2*1024**2)
        if source == expected and str(job) == dispatch['job_id']:
            return dict(job_id=str(job), script=source,
                        requested_resources=cpu_request(raw, node['effective_arguments']))
    except (AttributeError, OSError, ValueError, KeyError, TypeError):
        pass
    return {'status': 'unverified'}


def native_samples(work, native, attempt_id, count):
    """Select stable evidence from the same native bytes that passed reconciliation."""
    samples = []
    for source in native['raw_sources']:
        relative = str(Path(source['path']).relative_to(work))
        samples.append(dict(path=relative, size=source['size'], sha256=source['sha256'],
                            facts=dict(nonempty=source['size'] > 0, matched_pore_csv=True)))
    samples.sort(key=lambda item: hashlib.sha256(f"{attempt_id}\0{item['path']}".encode()).digest())
    return samples[:max(0, count)]
