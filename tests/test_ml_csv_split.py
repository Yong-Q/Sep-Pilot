"""Local split regression. Training fixtures use synthetic labels."""
import random
from types import SimpleNamespace

import pytest

from agents.ml_dataset import read_version
from agents.ml_runtime import MLRuntime
from agents.ml_tool_adapter import _csv_split, _initialize

RULE = dict(train_fraction=.6, valid_fraction=.2, test_fraction=.2, seed=42)


def _samples(n):
    return [(str(i), None, None, i) for i in range(n)] + [('pool', None, None, None)]


def test_default_small_split_is_unchanged():
    ids = [str(i) for i in range(8)]
    random.Random(42).shuffle(ids)
    assert _csv_split(_samples(8)) == {
        'train': ids[4:] + ['pool'], 'valid': ids[2:4], 'test': ids[:2]}


def test_fraction_rounding_seed_and_unlabelled_pool():
    samples = _samples(12)
    split = _csv_split(samples, RULE)
    assert split == _csv_split(samples, {k: v for k, v in RULE.items() if k != 'seed'})
    assert split != _csv_split(samples, dict(RULE, seed=7))
    assert [len(split[k]) for k in ('train', 'valid', 'test')] == [8, 3, 2]
    assert split['train'][-1] == 'pool'
    assert sorted(sum(split.values(), [])) == sorted(row[0] for row in samples)
    assert _csv_split(samples, split) == split


@pytest.mark.parametrize('rule,reason', [
    ({}, 'requires'), ({'train_fraction': .6}, 'requires'),
    (dict(RULE, test=[]), 'requires'), (dict(RULE, typo=1), 'requires'),
    (dict(RULE, seed=1.1), 'integer'), (dict(RULE, seed=True), 'integer'),
    (dict(RULE, valid_fraction=0), 'finite'), (dict(RULE, test_fraction=True), 'finite'),
    (dict(RULE, train_fraction='0.6'), 'finite'), (dict(RULE, valid_fraction=float('nan')), 'finite'),
    (dict(RULE, test_fraction=.19), 'sum'),
    (dict(RULE, train_fraction=.1, test_fraction=.7), 'four labelled'),
    (dict(RULE, valid_fraction=.399, test_fraction=.001), 'one labelled'),
])
def test_invalid_split(rule, reason):
    with pytest.raises(ValueError, match=reason):
        _csv_split(_samples(30), rule)


def test_csv_freezes_fixed_ids_and_honours_new_seed(tmp_path):
    root = tmp_path/'runs'/'user1'/'conv1'
    root.mkdir(parents=True)
    source = root/'train.csv'
    source.write_text('sample_id,volume,PLD_A\n' + ''.join(f'm{i},{100+i},{i/10}\n' for i in range(30)))
    rt = MLRuntime(root, tmp_path/'state.json', submitter=lambda: pytest.fail('unexpected job'))

    def load(rule):
        args = dict(data_csv=str(source), target='PLD_A', synthetic_fixture=True, split=rule)
        _initialize(rt, args, SimpleNamespace(project_root=tmp_path))
        head = rt.snapshot()['head']
        return read_version(root, head['path'], head['sha256'])

    original = load(RULE)
    assert original['source_declaration']['split_request'] == RULE
    assert [len(original['split'][k]) for k in ('train', 'valid', 'test')] == [18, 6, 6]
    assert load(dict(RULE, seed=17))['split'] != original['split']
    assert load(RULE) == original
    assert load(original['split'])['split'] == original['split']
    bad = dict(original['split'], test=original['split']['train'])
    with pytest.raises(ValueError, match='overlap'):
        load(bad)


def test_schema_split_alternatives():
    jsonschema = pytest.importorskip('jsonschema')
    from agents.registry import _SCHEMAS
    schema = _SCHEMAS['ml_train']['schema']
    for accepted in [RULE, _csv_split(_samples(12))]:
        jsonschema.validate(dict(data_csv='source.csv', split=accepted), schema)
    for bad in [dict(data_csv='source.csv', split=dict(RULE, train=[])),
                dict(dataset_manifest='manifest.json', split=RULE)]:
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(bad, schema)
