"""Validate data delivery requirements before any upstream dispatch."""
import copy

import pytest

from agents.registry import get_registry
from agents.workflow_compiler import compile_workflow_changes
from agents.workflow_patch import WorkflowContractError
from tests.test_data_sandbox import owned, run


def export(root, source):
    out = root / 'summary'
    names = dict(type='array', maxItems=3, items={'type': 'string'}, uniqueItems=True)
    output = dict(format='json', name='out.json',
                  json_schema=dict(type='object', properties={'names': names}, required=['names']))
    args = dict(script="import json\njson.dump({'names': []}, open('/output/out.json', 'w'))",
                input_files=[dict(path=str(source), input_id='samples', format='csv')],
                output_dir=str(out), declared_outputs=[output])
    return dict(operation='upsert', step_id='export', node=dict(
        step_id='export', agent='analyst', tool='run_analysis_sandbox', arguments=args,
        depends_on=[], expected_outputs=[str(out / 'artifacts/out.json')]))


@pytest.mark.parametrize('mode', ['new', 'update', 'automatic', 'online', 'third_party'])
def test_native_export_offline_only_when_unambiguous(tmp_path, mode):
    root, source = owned(tmp_path)
    change = export(root, source)
    prior = []
    args = change['node']['arguments']
    if mode == 'online':
        args['network_access'] = True
    if mode == 'third_party':
        args['script'] = 'import requests\n' + args['script']
    if mode in ('automatic', 'update'):
        prior = [copy.deepcopy(change['node'])]
        if mode == 'update':
            prior[0]['arguments']['network_access'] = False
    compiled = compile_workflow_changes([change], get_registry(), tmp_path, root, existing_steps=prior)
    applied = compiled.changes[0]['node']['arguments']
    if mode in ('automatic', 'third_party'):
        assert 'network_access' not in applied
    elif mode == 'online':
        assert applied['network_access'] is True
    else:
        assert applied['network_access'] is False
        assert 'network_access' not in args
        assert compiled.defaults_applied[-1]['source'] == 'local_data_export'


@pytest.mark.parametrize('problem', ['unbounded', 'nested', 'invalid', 'regex', 'remote'])
def test_invalid_declarations_fail_before_workflow_activation(tmp_path, problem):
    root, source = owned(tmp_path)
    change = export(root, source)
    names = change['node']['arguments']['declared_outputs'][0]['json_schema']['properties']['names']
    if problem == 'unbounded':
        names.pop('maxItems')
    elif problem == 'nested':
        names['items']['type'] = 'object'
    elif problem == 'invalid':
        names['type'] = 'unknown'
        names.pop('uniqueItems')
    elif problem == 'regex':
        names['items']['pattern'] = '(a+)+$'
    else:
        names['items']['$ref'] = 'https://example.invalid/schema'
    with pytest.raises(WorkflowContractError) as failure:
        compile_workflow_changes([change], get_registry(), tmp_path, root)
    assert 'declared_outputs.0.json_schema' in str(failure.value.details)
    assert not (root / 'summary').exists()


@pytest.mark.parametrize('duplicate', [False, True])
def test_unique_items_accepts_empty_but_rejects_duplicate_names(tmp_path, duplicate):
    root, source = owned(tmp_path)
    args = export(root, source)['node']['arguments']
    script = args['script'].replace('[]', "['same', 'same']") if duplicate else args['script']
    result = run(root, source, script, args['declared_outputs'])
    assert result['ok'] is not duplicate
    assert (root / 'attempt' / 'artifacts' / 'out.json').exists() is not duplicate
