"""An alternate runs directory must not become an SDK or an import root."""
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from agents import installations, watch_context
from agents.runtime_health_probe import inspect_runtime_health
from bimem_agent import python_child


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    sdk = python_child.project_root()
    workspace = tmp_path/'deployed'
    owner = workspace/'runs'/'tester'/'conversation'
    owner.mkdir(parents=True)
    for name in ('agents','tools','bimem_agent'):
        (workspace/name).symlink_to(sdk/name, target_is_directory=True)
    monkeypatch.setattr(watch_context, 'get_context', lambda: dict(username='tester', conv_id='conversation'))

    def installed(root, arguments):
        assert root == sdk
        return {'python': (Path(sys.executable), 'executable')}

    monkeypatch.setattr(installations, 'cdft_installation_files', installed)
    return SimpleNamespace(project_root=workspace), owner


def test_preparation_probe_uses_only_host_modules_and_existing_owner(isolated):
    config, owner = isolated
    for path in [config.project_root, owner]:
        (path/'sitecustomize.py').write_text("raise SystemExit('untrusted initialization')")
        (path/'cdft_submit.py').write_text("raise AssertionError('wrong module')")
    before = set(owner.iterdir())
    result = inspect_runtime_health('run_cdft', {'action':'pipeline'}, config)
    assert result['ok'] and result['reason']=='imports_verified'
    assert result['cwd']==result['owned_root']==str(owner)
    assert result['sdk_root']==str(python_child.project_root())
    assert result['source_before']==result['source_after']
    assert not result['solver_verified'] and set(owner.iterdir())==before
    assert all(Path(m['path']).is_relative_to(python_child.project_root()) for m in result['module_facts'])


@pytest.mark.parametrize('name', ['agents','bimem_agent','tools'])
def test_foreign_or_partial_sdk_cannot_run(isolated, monkeypatch, name):
    config, _ = isolated
    alias = config.project_root/name
    alias.unlink()
    alias.mkdir()
    monkeypatch.setattr(python_child, 'run_project_python', lambda *a,**kw:pytest.fail('must not execute'))
    result = inspect_runtime_health('run_cdft', {}, config)
    assert not result['ok'] and result['reason']=='sdk_root_mismatch'


@pytest.mark.parametrize('error', ['missing_owner','missing_cwd','outside','symlink','symlink_owner'])
def test_invalid_owner_or_job_directory_still_fails_closed(isolated, monkeypatch, error):
    config, owner = isolated
    arguments = {}
    if error=='missing_owner':
        monkeypatch.setattr(watch_context, 'get_context', lambda: {})
    elif error=='symlink_owner':
        owner.rename(owner.parent/'other')
        owner.symlink_to(owner.parent/'other', target_is_directory=True)
    elif error=='outside':
        arguments['job_work_dir']=str(owner.parent)
    elif error=='symlink':
        (owner/'work').symlink_to(owner.parent,target_is_directory=True)
        arguments['job_work_dir']=str(owner/'work')
    else:
        arguments['job_work_dir']=str(owner/'not-created')
    monkeypatch.setattr(python_child, 'run_project_python', lambda *a,**kw:pytest.fail('must not execute'))
    result = inspect_runtime_health('run_cdft', arguments, config)
    assert not result['ok'] and not result['solver_verified']
