"""Operator guest adapter discovery and command construction, without a scheduler."""
import json
import shlex
import sys

import pytest

from agents import registry
from agents.config import AgentConfig
from bimem_agent import paths


TOOL = 'build_guest_forcefield'


@pytest.fixture
def guest(tmp_path, monkeypatch):
    runtime = tmp_path / 'runtime.json'
    script = tmp_path / 'adapter folder' / 'adapter.py'
    script.parent.mkdir()
    script.write_text('raise AssertionError("installation probe executed external code")')
    runtime.write_text(json.dumps({'software': {'guest_forcefield_script': str(script)}}))
    monkeypatch.setattr(paths, 'RUNTIME_CONFIG_PATH', runtime)
    monkeypatch.setattr(registry, 'get_config', lambda: AgentConfig(project_root=tmp_path))
    submissions = []
    monkeypatch.setattr(registry.slurm, 'submit_and_return',
                        lambda **kw: submissions.append(kw) or {'submitted': True})
    paths.load_runtime_config.cache_clear()
    try:
        yield tmp_path, script, runtime, submissions
    finally:
        paths.load_runtime_config.cache_clear()


def inspect():
    return registry.get_registry().execute_dict('inspect_runtime', {'tool_name': TOOL})


@pytest.mark.parametrize('extension,charge', [('MOL', 0), ('mol2', -2), ('sdf', 1)])
def test_guest_command_binds_configured_script_and_charge(guest, extension, charge):
    root, script, _, submissions = guest
    path = root / ('sample molecule.' + extension)
    path.write_text('fixture')
    args = {'name': 'guest', 'input_path': path.name, 'output_dir': 'output directory', 'charge': charge}
    result = registry.get_registry().execute_dict(TOOL, args)
    assert result['submitted'] and len(submissions) == 1
    argv = shlex.split(submissions[0]['command'].splitlines()[-1])
    assert argv == [sys.executable, str(script), '--name', 'guest', '--outdir', str(root / 'output directory'),
                    '--input', str(path), '--charge', str(charge)]
    assert submissions[0]['work_dir'] == str(root / 'output directory')


@pytest.mark.parametrize('invalid', [{'input_path': 'xtbopt.xyz'}, {'input_path': 'missing.mol'},
                                      {'input_path': 'empty.sdf'}, {'charge': True}, {'charge': 0.5},
                                      {'charge': '1'}, {'charge': 2.0}])
def test_invalid_guest_arguments_never_submit(guest, invalid):
    root, _, _, submissions = guest
    (root / 'xtbopt.xyz').write_text('fixture')
    (root / 'input.mol').write_text('fixture')
    (root / 'empty.sdf').touch()
    args = dict(name='guest', output_dir='work', input_path='input.mol')
    result = registry.get_registry().execute_dict(TOOL, {**args, **invalid})
    assert result['submitted'] is False and not submissions
    if invalid.get('input_path') == 'xtbopt.xyz':
        assert 'XYZ' in str(result['issues']) and 'MOL2' in str(result['issues'])


def test_guest_input_is_required_in_discovery_and_execution(guest):
    _, _, _, submissions = guest
    tools = registry.get_registry()
    schema = tools.tool_schema(TOOL)['input_schema']
    assert 'input_path' in schema['required']
    assert schema['properties']['charge']['type'] == 'integer'
    result = tools.execute_dict(TOOL, dict(name='guest', output_dir='work'))
    assert result['missing_parameters'] == ['input_path'] and not submissions


@pytest.mark.parametrize('issue', ['relative', 'missing', 'empty', 'invalid', 'wrapper', 'unset'])
def test_unavailable_config_is_rejected_before_submission(guest, issue):
    root, script, runtime, submissions = guest
    (root / 'input.mol').write_text('fixture')
    if issue == 'relative':
        runtime.write_text(json.dumps({'software': {'guest_forcefield_script': script.name}}))
    elif issue == 'unset':
        runtime.write_text('{}')
    elif issue == 'missing':
        script.rename(script.with_suffix('.old'))
    elif issue == 'wrapper':
        script.write_text('INCUBATOR_SCRIPTS = 1\nfrom build_guest_forcefield import main')
    else:
        script.write_text('' if issue == 'empty' else 'invalid(')
    facts = inspect()
    assert facts['read_only'] and not facts['ok']
    assert 'guest_forcefield_script' in str(facts['checks'])
    result = registry.get_registry().execute_dict(TOOL, dict(name='guest', output_dir='work', input_path='input.mol'))
    assert result['submitted'] is False and not submissions
    assert result['error_kind'] == 'guest_forcefield_installation'


def test_probe_is_read_only_and_tracks_external_changes(guest):
    root, script, _, submissions = guest
    first = inspect()
    assert first['read_only'] and first['ok']
    assert not first['runtime_health_probe']['solver_verified']
    assert any(item.get('path') == str(script) for item in first['checks'])
    script.write_text('raise RuntimeError("must not run")')
    second = inspect()
    assert second['ok'] and first['runtime_fingerprint'] != second['runtime_fingerprint']
    assert not submissions and not (root / 'work').exists()
