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
    if (not left or not extra or extra in left or len(set(left)) != len(left)
            or right.count(extra) != 1 or [x for x in right if x != extra] != left):
        raise ValueError('a column edit changed the original header')
    index = right.index(extra)
    count = 0
    for row in before:
        current = next(after)
        if (len(row) != len(left) or len(current) != len(right)
                or current[:index] + current[index+1:] != row):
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
        original = execute(prior)
        def inputs(run):
            return [(x['source_path'], x['sha256'], x['bytes']) for x in run['inputs']]
        if not inputs(result) or inputs(original) != inputs(result):
            raise ValueError('comparison input identity changed')
        baseline = _artifact(root, original, name)
        count = compare_csv(baseline, expected, proof['column'])
        return dict(ok=True, rows=count, column=proof['column'],
                    before_sha256=hashlib.sha256(baseline).hexdigest(),
                    after_sha256=hashlib.sha256(expected).hexdigest())
    except (KeyError, TypeError, ValueError, StopIteration, csv.Error, OSError):
        return dict(ok=False, status='failed', error_kind='table_preservation_failed',
                    error='Offline CSV comparison could not verify unchanged original rows and columns. '
                          'The edited table was not published. Keep the existing upstream jobs.',
                    executed=True, scientific_acceptance=False)
