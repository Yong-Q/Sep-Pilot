"""Revalidate original report content across shared-storage timestamp changes."""
import os

import pytest

from agents import report_authoring as report
from agents.gcmc_report_inputs import directory_fact


def packet(*facts):
    value = {"file_facts": list(facts)}
    return dict(value, packet_sha256=report._digest(value))


def test_metadata_drift_keeps_stable_bytes_and_directory_membership(tmp_path):
    folder = tmp_path / "native"
    folder.mkdir()
    path = folder / "values.csv"
    path.write_bytes(b"x\n1\n")
    _, source = report._read(tmp_path, path, {"bytes": 0})
    evidence = packet(source, directory_fact(tmp_path, folder))
    for item in (path, folder):
        os.utime(item, (1000, 1000))
    assert report.sources_unchanged(tmp_path, evidence)
    (folder / "new.csv").write_bytes(b"x\n2\n")
    assert not report.sources_unchanged(tmp_path, evidence)


@pytest.mark.parametrize("mutation", ["replace", "rewrite", "symlink"])
def test_metadata_drift_cannot_hide_a_source_change(tmp_path, mutation):
    path = tmp_path / "source"
    path.write_bytes(b"data")
    _, source = report._read(tmp_path, path, {"bytes": 0})
    evidence = packet(source)
    other = tmp_path / "copy"
    other.write_bytes(path.read_bytes())
    if mutation == "replace":
        other.replace(path)
    elif mutation == "rewrite":
        path.write_bytes(b"edit")
    else:
        path.unlink()
        path.symlink_to(other)
    assert not report.sources_unchanged(tmp_path, evidence)


def test_metadata_change_during_verification_fails(tmp_path, monkeypatch):
    first = tmp_path / "first"
    second = tmp_path / "second"
    for item in (first, second):
        item.write_bytes(b"data")
    read = report._read
    evidence = packet(*(read(tmp_path, item, {"bytes": 0})[1] for item in (first, second)))

    def concurrent_update(root, name, budget):
        if name == "second":
            os.utime(first, (1000, 1000))
        return read(root, name, budget)

    monkeypatch.setattr(report, "_read", concurrent_update)
    assert not report.sources_unchanged(tmp_path, evidence)



@pytest.mark.parametrize('change', ['settled', 'repeated', 'bytes'])
def test_only_unpublished_packet_rechecks_transient_drift_once(tmp_path, monkeypatch, change):
    first, second = tmp_path / 'first', tmp_path / 'second'
    for item in (first, second):
        item.write_bytes(b'data')
    read = report._read
    evidence = packet(*(read(tmp_path, item, {'bytes': 0})[1] for item in (first, second)))
    passes = []

    def update(root, name, budget):
        if name == 'first':
            passes.append(name)
        elif name == 'second' and (len(passes) == 1 or change == 'repeated'):
            if change == 'bytes':
                first.write_bytes(b'edit')
            os.utime(first, (1000, 1000 + len(passes)))
        return read(root, name, budget)

    monkeypatch.setattr(report, '_read', update)
    assert report.sources_unchanged(tmp_path, evidence, assembling=True) is (change == 'settled')
    assert len(passes) == 2



@pytest.mark.parametrize('mutation', ['time', 'replacement', 'bytes', 'legacy'])
def test_write_receipt_guards_file_identity_during_cache_reuse(tmp_path, monkeypatch, mutation):
    from types import SimpleNamespace
    from agents import registry
    from agents.output_contract import verified_write_artifact

    target = tmp_path / 'report.csv'
    monkeypatch.setattr(registry, 'get_config', lambda: SimpleNamespace(project_root=tmp_path))
    receipt = registry._exec_write_file({'path': str(target), 'content': 'abc'})
    assert receipt['status'] == 'ok'
    node = {'contract': {'tool': 'write_file'}, 'result': receipt}
    before = target.stat().st_mtime_ns
    if mutation == 'replacement':
        fresh = tmp_path / 'new'
        fresh.write_text('abc')
        fresh.replace(target)
    elif mutation == 'bytes':
        target.write_text('xyz')
    elif mutation == 'legacy':
        receipt.pop('file_identity')
    changed = before + 1000000 if mutation == 'time' else before
    os.utime(target, ns=(changed, changed))
    answer = verified_write_artifact(node, tmp_path, {str(target): {'size': 3, 'mtime_ns': before}})
    assert answer is (None if mutation == 'legacy' else mutation == 'time')
