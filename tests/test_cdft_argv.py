"""CLI review must keep each material paired with its own native diagnostics."""
import pytest
from agents.sandbox_cli_review import _argv


def invocation(code, files):
    node = {'contract': {'depends_on': ['batch']}}
    source = {'input_sources': [{'path': path, 'sha256': str(i)*64}
                                for i,path in enumerate(['/work/results.csv', *files])],
              'artifact_observations': []}
    workflow = {'nodes': {'batch': {'status': 'succeeded', 'job_ids': ['42'],
                                   'contract': {'tool': 'run_cdft', 'arguments': {
                                       'bulk_densities': [2e-5], 'gas': 'H2'}}}}}
    return _argv(code,node,source,workflow)


def test_multi_material_cli_keeps_native_file_order():
    code = """
p.add_argument('--results')
p.add_argument('--bulk-density', type=float)
p.add_argument('--material', action='append', nargs=3, metavar=('MOF','OUTPUT_DAT','SOLVER_LOG'))
p.add_argument('--output')
"""
    args, inputs, _ = invocation(code, ['/batch/B/output.dat', '/batch/A/solver.log',
                                        '/batch/B/solver.log', '/batch/A/output.dat'])
    assert args == ['analysis.py', '--results', '/inputs/source.csv',
                    '--material', 'A', '/inputs/source4.log', '/inputs/source2.log',
                    '--material', 'B', '/inputs/source1.log', '/inputs/source3.log',
                    '--bulk-density', '2e-05', '--output', '/output/result.csv']
    assert len(inputs)==5
    with pytest.raises(ValueError):
        invocation(code, ['/batch/B/output.dat', '/batch/A/solver.log'])
    with pytest.raises(ValueError):
        invocation(code.replace('OUTPUT_DAT','UNKNOWN'), ['/batch/B/output.dat','/batch/B/solver.log'])


def test_positional_cli_does_not_silently_drop_log_files():
    code = """
p.add_argument('table')
p.add_argument('dest')
p.add_argument('--log', action='append', metavar='MATERIAL=PATH')
p.add_argument('--bulk-density')
"""
    args, inputs, _ = invocation(code, ['/work/a/solver.log','/work/b/solver.log'])
    assert args == ['analysis.py', '/inputs/source.csv', '/output/result.csv',
                    '--log','a=/inputs/source1.log','--log','b=/inputs/source2.log',
                    '--bulk-density','2e-05']
    assert len(inputs)==3
    with pytest.raises(ValueError):
        invocation(code,['/work/a/solver.log','/work/a/solver.log'])
    with pytest.raises(ValueError):
        invocation(code,['/work/a/unknown.dat'])
