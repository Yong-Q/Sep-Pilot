"""Bounded endpoint facts from one native, stage-delimited LAMMPS run."""
import math

from .md_result_facts import parse_md_thermo


def production_summary(raw):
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
