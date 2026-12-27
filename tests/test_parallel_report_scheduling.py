import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from agents.membrane import SURROGATE, UNIMOF
from agents.parallel_workflow import resources_for, conflicts
from agents.report_authoring import _open_parent
from agents.workflow_compiler import expand_parallel_report_nodes


def test_direct_paired_report_remains_direct_after_replacing_figure(tmp_path):
    old = [{'step_id': name, 'tool': name} for name in (SURROGATE, UNIMOF)]
    old.append(dict(step_id='report', tool='generate_scientific_report',
                    arguments={'source_steps': [SURROGATE, UNIMOF, 'chart']}))
    sources = [SURROGATE, UNIMOF, 'chart_v2']
    changes = [
        dict(operation='upsert', step_id='chart_v2', node={'tool': 'generate_result_figures'}),
        dict(operation='upsert', step_id='report', node=dict(tool='generate_scientific_report',
             depends_on=sources, arguments={'source_steps': sources, 'output_path': 'new.md'}))]
    assert expand_parallel_report_nodes(changes, tmp_path, existing_steps=old) == changes


def test_compiled_fragments_share_parent_but_preserve_path_and_explicit_locks(tmp_path):
    root = tmp_path / 'runs/u/c'
    sources = ['source1', 'source2']
    node = dict(step_id='report', tool='generate_scientific_report', depends_on=sources,
                arguments={'source_steps': sources, 'output_path': str(root / 'report.md')})
    expanded = expand_parallel_report_nodes([dict(operation='upsert', step_id='report', node=node)], root)
    a, b, parent = [entry['node'] for entry in expanded]
    def overlap():
        return any(conflicts(x, y) for x in resources_for(a, tmp_path, root)
                   for y in resources_for(b, tmp_path, root))
    assert parent['depends_on'] == [a['step_id'], b['step_id']]
    assert not overlap()
    a['resource_locks'] = b['resource_locks'] = ['shared']
    assert overlap()
    a['resource_locks'] = b['resource_locks'] = []
    b['arguments']['output_path'] = a['arguments']['output_path']
    assert overlap()


@pytest.mark.parametrize('symlink', (False, True))
def test_sibling_directory_creation_still_refuses_symlinks(tmp_path, monkeypatch, symlink):
    root = tmp_path / 'runs/u/c'
    root.mkdir(parents=True)
    barrier = Barrier(2)
    original = os.mkdir

    def mkdir(name, mode, *, dir_fd):
        barrier.wait(timeout=3)
        if symlink:
            os.symlink(tmp_path, name, dir_fd=dir_fd)
            raise FileExistsError(name)
        original(name, mode, dir_fd=dir_fd)
    monkeypatch.setattr(os, 'mkdir', mkdir)

    def open_fragment(i):
        try:
            fd, name = _open_parent(root, Path('fragment') / f'{i}.md', create=True)
        except OSError:
            return False
        os.close(fd)
        return True

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(open_fragment, (1, 2))) == [not symlink] * 2
