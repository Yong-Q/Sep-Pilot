"""Reconcile Zeo++ summary rows against the attempt's own raw output."""
import csv
import io
import math
from pathlib import Path

from .ml_dataset import read_owned


def inspect_pore(root, work, arguments, result):
    root, work = Path(root), Path(work)
    properties = arguments.get('properties','all')
    if properties not in ('all','diameters') or result.get('properties','all') != properties:
        raise ValueError('Zeo++ property selection differs from dispatch')
    diameters = properties == 'diameters'
    path = Path(arguments['output_csv'])
    if not path.is_absolute() or str(path) != result.get('output_csv') or str(work) != result.get('work_dir'):
        raise ValueError('Zeo++ CSV or attempt directory differs from dispatch')
    # A completed allocation can still hold NFS write delegations.
    # Start the CSV and raw-file recalls together for small batches. Never
    # use directory names as material evidence, or follow a directory link.
    from .workload_budget import _owned_fd, recall_observations
    import os
    paths = [path]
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
                            paths.extend(directory / entry.name / (entry.name + suffix)
                                         for suffix in (('.res',) if diameters else ('.res', '.sa', '.volpo')))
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
        if diameters and set(row) != {'cif_name','di_A','df_A','dif_A'}:
            raise ValueError('Unexpected columns in diameter-only result')
        for suffix, fields in [('res', {'di_A':1, 'df_A':2, 'dif_A':3}),
                               ('sa', {'density_g_cm3':5, 'vsa_m2_cm3':9, 'gsa_m2_g':11}),
                               ('volpo', {'void_fraction':9, 'pore_vol_cm3_g':11})]:
            if diameters and suffix != 'res':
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
    return dict(source=source, raw_sources=raw_sources if len(rows)<=24 else [],
                attempted=count, completed=len(rows), rows=rows[:24], omitted=len(rows[24:]),
                probe_radius_A=None if diameters else arguments.get('probe_radius', 1.525),
                n_samples=None if diameters else arguments.get('n_samples',5000))
