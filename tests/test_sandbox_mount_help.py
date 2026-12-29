"""The advertised input mount must be identical to the read-only worker mount."""
import pytest

from agents.plot_input_adapter import describe, FORMATS
from agents.registry import _build_default_registry
from agents.sandbox_planning_contract import sandbox_input_path_issues


@pytest.mark.parametrize('tool', ['run_analysis_sandbox', 'plot_result_code'])
def test_mount_help_matches_adapter_and_declared_formats(tool):
    source = _build_default_registry().get(tool).input_schema['properties']['input_files']
    formats = source['items']['properties']['format']['enum']
    guidance = source['description']
    for name in formats:
        assert f'{name} → /inputs/<input_id>{FORMATS[name]}' in guidance
    assert ('png →' in guidance) == (tool == 'run_analysis_sandbox')
    descriptor = dict(path='/owned/structure.cif', input_id='A', format='text')
    filename, audit = describe(b'data_x\n_cell_length_a 12.3\n', descriptor, 0)
    assert audit['sandbox_path'] == '/inputs/' + filename == '/inputs/A.log'
    assert audit['sandbox_path'] in guidance and '/inputs/audit.json' in guidance
    assert not sandbox_input_path_issues("open('/inputs/A.log').read()", [descriptor])
    assert sandbox_input_path_issues("open('/inputs/A.txt').read()", [descriptor])
