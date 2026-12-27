"""Bind upstream pore tables to a prospective adsorption dispatch."""
from pathlib import Path

from .report_recovery import _OwnedFiles


def read_pore_prerequisites(root, state, consumer):
    """Read the current approved tables, once per consumer and dispatch.

    A scheduler edge alone does not establish a file read. This receipt
    records byte identity, not a claim of physical or numerical validity.
    Never discover additional inputs by walking directories.
    """
    if consumer.get('tool') not in {'run_gcmc_isotherm', 'run_gcmc_batch'}:
        return []
    nodes = state.get('nodes', {})
    pending = list(consumer.get('depends_on', []))
    visited = set()
    tables = []
    while pending:
        step = pending.pop()
        if step in visited:
            continue
        visited.add(step)
        source = nodes[step]
        contract = source['contract']
        if contract.get('tool') == 'run_pore_analysis':
            if source.get('status') != 'succeeded':
                raise ValueError('pore prerequisite has not succeeded')
            # A legacy result without a declared CSV cannot supply a file
            # precondition. Never use an arbitrary path from a tool response.
            for name, fact in (source.get('artifacts') or {}).items():
                if Path(name).suffix.lower() == '.csv':
                    tables.append((step, name, fact))
            if not any(key == step for key, _, _ in tables):
                raise ValueError('missing approved pore CSV for ' + step)
        elif contract.get('tool') in {'read_file', 'run_analysis_sandbox', 'inspect_run'}:
            pending.extend(contract.get('depends_on', []))
    if not tables:
        return []
    owner = {k: state[k] for k in ('username', 'conv_id')}
    files = _OwnedFiles(root, owner)
    try:
        receipts = []
        for step, name, recorded in sorted(tables, key=lambda item: item[:2]):
            if not recorded or not recorded.get('size'):
                raise ValueError('pore CSV has no recorded output')
            _, current = files.read(name)
            if (current['size'] != recorded['size'] or current['mtime_ns'] != recorded['mtime_ns']
                    or recorded.get('sha256', current['sha256']) != current['sha256']):
                raise ValueError('pore CSV changed since validation: ' + step)
            receipts.append({'step_id': step, **current})
        return receipts
    finally:
        files.close()
