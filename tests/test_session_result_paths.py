from types import SimpleNamespace
import pytest
from agents import registry, workspace, watch_context


@pytest.fixture
def scoped(tmp_path, monkeypatch):
    for module in (registry, workspace):
        monkeypatch.setattr(module, 'get_config', lambda: SimpleNamespace(project_root=tmp_path))
    monkeypatch.setattr(watch_context,'get_context',lambda:{'username':'alice','conv_id':'trial'})
    root=tmp_path/'runs/alice/trial'
    for d in [tmp_path,root,tmp_path/'runs/alice/other']:
        (d/'sample').mkdir(parents=True)
        (d/'sample/values.csv').write_text(d.name)
    return root


def test_read_inspect_and_grep_use_current_result(scoped):
    name='sample/values.csv'
    row=registry._exec_read_file({'path':name})
    assert row['path']==str(scoped/name) and row['content']=='trial'
    assert str(scoped) in str(registry._exec_inspect({'path':'sample'}))
    assert 'trial' in str(registry._exec_grep_search({'path':'sample','pattern':'trial'}))
    assert registry._resolve_read_path('runs/alice/trial/'+name)==str(scoped/name)
    assert registry._resolve_read_path(str(scoped.parents[2]/name))==str(scoped.parents[2]/name)
    assert registry._resolve_fs_path(name)==str(scoped.parents[2]/name)


def test_scope_is_checked_after_resolution(scoped):
    (scoped/'alias').symlink_to(scoped.parent/'other/sample')
    for value in ['alias/values.csv','runs/alice/other/sample/values.csv']:
        assert 'error' in registry._exec_read_file({'path':value})
        assert 'error' in registry._exec_inspect({'path':value})
        assert 'error' in registry._exec_grep_search({'path':value,'pattern':'other'})
