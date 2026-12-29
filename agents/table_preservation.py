"""Check additive CSV edits against the prior offline export on identical inputs."""
import csv
import hashlib
import io
from pathlib import Path

from .plot_sandbox import _read


def _artifact(root, result, name):
    if (result.get('ok') is not True or result.get('exit_code') != 0
            or result.get('sandbox', {}).get('network') is not False
            or result.get('sandbox', {}).get('os_isolated') is not True):
        raise ValueError('offline comparison did not complete')
    item, = (a for a in result['artifacts'] if a['name'] == name)
    raw = _read(root, Path(item['path']), 8 * 1024**2)
    if hashlib.sha256(raw).hexdigest() != item['sha256']:
        raise ValueError('comparison artifact changed')
    return raw


def compare_csv(old, new, extra):
    """Require identical row order and cell contents, including undeclared columns."""
    def rows(data):
        return csv.reader(io.StringIO(data.decode('utf-8-sig'), newline=''), strict=True)
    before, after = rows(old), rows(new)
    left, right = next(before), next(after)
    extras = {extra} if isinstance(extra, str) else set(extra)
    if (not left or not extras or len(extras)>2 or not all(extras) or extras.intersection(left)
            or len(set(left)) != len(left) or any(right.count(x)!=1 for x in extras)
            or [x for x in right if x not in extras] != left):
        raise ValueError('a column edit changed the original header')
    retained = [i for i, label in enumerate(right) if label not in extras]
    count = 0
    for row in before:
        current = next(after)
        if (len(row) != len(left) or len(current) != len(right)
                or [current[i] for i in retained] != row):
            raise ValueError('a column edit changed existing data')
        count += 1
    if not count or next(after, None) is not None:
        raise ValueError('a column edit changed row membership')
    return count


def verify_extension(root, prior, result, proof, execute):
    """Only the old sandbox transform is replayed. Never invoke a producer."""
    try:
        if (prior['network_access'] is not False or not prior['input_files']
                or any(i['format'] != 'csv' for i in prior['input_files'])
                or hashlib.sha256(prior['script'].encode()).hexdigest() != proof['script_sha256']):
            raise ValueError('invalid prior export')
        name = proof['name']
        expected = _artifact(root, result, name)
        supplied = proof.get('supplied_source')
        if supplied and not any(item.get('source_path') == supplied['path']
                                and item.get('sha256') == supplied['sha256']
                                for item in result['inputs']):
            raise ValueError('supplied table changed after approval')
        original = execute(prior)
        def inputs(run):
            return [(x['source_path'], x['sha256'], x['bytes']) for x in run['inputs']]
        if not inputs(result) or inputs(original) != inputs(result):
            raise ValueError('comparison input identity changed')
        baseline = _artifact(root, original, name)
        count = compare_csv(baseline, expected, proof.get('extra_columns', proof['column']))
        return original, dict(ok=True, rows=count, column=proof['column'],
                    before_sha256=hashlib.sha256(baseline).hexdigest(),
                    after_sha256=hashlib.sha256(expected).hexdigest())
    except (KeyError, TypeError, ValueError, StopIteration, csv.Error, OSError):
        return None, dict(ok=False, status='failed', error_kind='table_preservation_failed',
                    error='Offline CSV comparison could not verify unchanged original rows and columns. '
                          'The edited table was not published. Keep the existing upstream jobs.',
                    executed=True, scientific_acceptance=False)


def extension_history(line, version, step, args):
    """Walk the exact chain of offline extensions across unrelated plan edits."""
    if version == 1:
        return []
    if not line or line.get('plan_version') != version:
        raise ValueError('missing current plan for offline export')
    current, = [n for n in line.get('steps', []) if n.get('step_id') == step]
    required = current.get('table_extension_version')
    checks = []
    cursor = args
    for record in reversed(line.get('plan_history', [])):
        prior = next((n for n in record.get('steps', []) if n.get('step_id') == step), None)
        if not prior or prior.get('tool') != 'run_analysis_sandbox':
            break
        old = prior['arguments']
        edit = record.get('table_extension') or {}
        if edit.get('step_id') != step:
            if old.get('script') != cursor.get('script'):
                break
            continue
        if (record.get('version') != edit.get('plan_version')
                or old['input_files'] != cursor['input_files']
                or old.get('network_access') is not False or cursor.get('network_access') is not False
                or old['output_dir'] != cursor['output_dir']):
            raise ValueError('inconsistent offline table revision')
        if required is not None and required != record['version'] + 1:
            raise ValueError('missing a prior table edit')
        checks.append((old, edit['preserve_table']))
        cursor = old
        required = prior.get('table_extension_version')
    if required:
        raise ValueError('incomplete offline table history')
    return checks


def compare_extensions(root, checks, result, execute):
    """Compare the final corrected artifact against each preceding column set."""
    observed = []
    for prior, proof in checks:
        result, comparison = verify_extension(root, prior, result, proof, execute)
        if not comparison['ok']:
            return comparison
        observed.append(comparison)
    return dict(ok=True, checks=observed)
