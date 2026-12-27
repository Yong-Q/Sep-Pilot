"""Read reuse must preserve scoped visibility and independent process commits."""
import json
import multiprocessing
import os

import pytest

from agents import task_line


def _writer(path, step):
    task_line.TaskLineStore(path).upsert_step('one', step, username='alice', conv_id='session')


def test_repeated_scoped_reads_decode_once_and_return_independent_values(tmp_path, monkeypatch):
    store = task_line.TaskLineStore(tmp_path / 'lines.json')
    for owner in ('alice', 'bob'):
        store.upsert_step('one', 'step', username=owner, conv_id='session', job_ids=['42'],
                          arguments={'gases': ['ethane']})
    original = json.loads
    calls = []

    def decode(data):
        calls.append(len(data))
        return original(data)

    monkeypatch.setattr(task_line.json, 'loads', decode)
    for _ in range(3):
        line = store.get_line('one', 'alice', 'session')
        assert line['username'] == 'alice'
        assert line['steps'][0]['arguments']['gases'] == ['ethane']
        line['steps'][0]['arguments']['gases'].clear()
        assert store.get_line('one', 'alice', 'another') is None
        assert len(store.get_by_conv('session', 'bob')) == 1
        store.get_by_conv('session', 'alice')[0]['steps'].clear()
        store.get_by_job('42')[0]['steps'].clear()
        store.all_lines()[0]['steps'].clear()
    assert len(calls) == 1


def test_external_replacement_edit_removal_corruption_and_recovery(tmp_path):
    path = tmp_path / 'lines.json'
    path.write_text('{"one":{"title":"old"}}')
    store = task_line.TaskLineStore(path)
    when = path.stat().st_mtime_ns

    def read():
        return store.get_line('one', '', '')

    assert read()['title'] == 'old'
    other = tmp_path / 'replacement'
    other.write_text('{"one":{"title":"new"}}')
    os.utime(other, ns=(when, when))
    other.replace(path)
    assert read()['title'] == 'new'
    path.write_text('{"one":{"title":"now"}}')
    os.utime(path, ns=(when, when))
    assert read()['title'] == 'now'
    path.write_text('broken')
    with pytest.raises(RuntimeError, match='preserving'):
        read()
    with pytest.raises(RuntimeError, match='preserving'):
        store.begin_line('two')
    assert path.read_text() == 'broken'
    path.unlink()
    assert read() is None
    assert store.all_lines() == []
    store.begin_line('two')
    assert list(json.loads(path.read_text())) == ['two']


def test_failed_writer_and_mutable_write_inputs_cannot_poison_reader(tmp_path, monkeypatch):
    store = task_line.TaskLineStore(tmp_path / 'lines.json')
    store.begin_line('one')['title'] = 'unsaved'
    assert store.get_line('one', '', '')['title'] == 'one'
    args = {'gas': ['C2H4']}
    store.upsert_step('one', 'step', arguments=args)
    args['gas'].clear()
    assert store.get_line('one', '', '')['steps'][0]['arguments']['gas'] == ['C2H4']
    with monkeypatch.context() as patch:
        patch.setattr(store, '_save', lambda: (_ for _ in ()).throw(RuntimeError('commit failed')))
        with pytest.raises(RuntimeError, match='commit failed'):
            store.begin_line('other')
    assert store.get_line('other', '', '') is None


def test_other_processes_publish_without_lost_steps(tmp_path):
    path = tmp_path / 'task.json'
    store = task_line.TaskLineStore(path)
    store.begin_line('one', 'alice', 'session')
    assert store.get_line('one', 'alice', 'session')['steps'] == []
    ctx = multiprocessing.get_context('spawn')
    children = [ctx.Process(target=_writer, args=(path, step)) for step in ['a', 'b']]
    try:
        for child in children:
            child.start()
        for child in children:
            child.join(20)
            assert child.exitcode == 0
    finally:
        for child in children:
            if child.is_alive():
                child.terminate()
                child.join(5)
    line = store.get_line('one', 'alice', 'session')
    assert {step['step_id'] for step in line['steps']} == {'a', 'b'}


def test_legacy_overlay_and_fallback_follow_current_files(tmp_path, monkeypatch):
    primary = tmp_path / 'main.json'
    legacy = tmp_path / 'legacy.json'
    monkeypatch.delenv('BIMEM_TASK_LINE_FILE', raising=False)
    monkeypatch.setattr(task_line, 'LINE_FILE', str(primary))
    monkeypatch.setattr(task_line, 'LEGACY_LINE_FILE', str(legacy))
    primary.write_text('{"one":{"title":"primary","updated_at":"2"}}')
    os.utime(primary, (100, 100))
    store = task_line.TaskLineStore()
    assert store.all_lines()[0]['title'] == 'primary'
    legacy.write_text('{"one":{"title":"legacy","updated_at":"3"}}')
    assert store.all_lines()[0]['title'] == 'legacy'
    os.utime(legacy, (50, 50))
    assert store.all_lines()[0]['title'] == 'primary'
    primary.unlink()
    assert store.all_lines()[0]['title'] == 'legacy'
    legacy.unlink()
    assert store.all_lines() == []


def test_replacement_while_decoding_retries_without_caching_stale_data(tmp_path, monkeypatch):
    path = tmp_path / 'lines.json'
    successor = tmp_path / 'successor.json'
    store = task_line.TaskLineStore(path)
    path.write_text('{"one":{"title":"old"}}')
    successor.write_text('{"one":{"title":"new"}}')
    original = json.loads

    def swap(data):
        decoded = original(data)
        if decoded['one']['title'] == 'old':
            successor.replace(path)
        return decoded

    monkeypatch.setattr(task_line.json, 'loads', swap)
    assert store.get_line('one', '', '')['title'] == 'new'
    assert store.all_lines() == [{'title': 'new'}]


@pytest.mark.parametrize("available", [True, False])
def test_in_place_edit_with_identical_stat_in_large_document(tmp_path, monkeypatch, available):
    path = tmp_path / 'lines.json'
    prefix = b'{"one":{"padding":"' + b'x' * 2_000_000 + b'","title":"'
    path.write_bytes(prefix + b'old","suffix":"' + b'y' * 2_000_000 + b'"}}')
    when = path.stat().st_mtime_ns
    # Emulate a coarse filesystem clock even on hosts with fine resolution.
    monkeypatch.setattr(task_line, '_identity', lambda st: (st.st_ino, st.st_size))
    if not available:
        monkeypatch.setattr(task_line, '_watch_sources', lambda sources: None)
    store = task_line.TaskLineStore(path)
    if available:
        assert store._read_watch is not None
    assert store.get_line('one', '', '')['title'] == 'old'
    with path.open('r+b') as stream:
        stream.seek(len(prefix))
        stream.write(b'new')
    os.utime(path, ns=(when, when))
    assert store.get_line('one', '', '')['title'] == 'new'


def test_large_cached_read_does_not_reopen_document(tmp_path, monkeypatch):
    path = tmp_path / 'lines.json'
    path.write_text(json.dumps({'one': {'title': 'first'}, 'two': {'payload': 'x' * 4_000_000}}))
    store = task_line.TaskLineStore(path)
    assert store._read_watch is not None
    original = open

    def checked(name, *args, **kwargs):
        assert os.fspath(name) != str(path)
        return original(name, *args, **kwargs)

    monkeypatch.setattr(task_line, 'open', checked, raising=False)
    assert store.get_line('one', '', '') == {'title': 'first'}
