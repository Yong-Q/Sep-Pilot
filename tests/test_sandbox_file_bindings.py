"""Bind structured sandbox paths before schema checks, then recheck actual bytes."""
import copy

import pytest

from agents.registry import _build_default_registry
from agents.workflow_compiler import compile_workflow_changes
from agents.workflow_patch import WorkflowContractError
from tests.test_parallel_workflow import eventually, factory, node


def sandbox(root, step, deps, files):
    work = root / step
    return node(step, tool='run_analysis_sandbox', deps=deps, args={
        'script': "from pathlib import Path\nPath('/output/result.csv').write_bytes(Path('/inputs/data.csv').read_bytes())",
        'network_access': False, 'input_files': files, 'output_dir': str(work),
        'declared_outputs': [{'name':'result.csv','format':'csv','required_columns':['df_A']}],
    }, outputs=[str(work/'artifacts/result.csv')])


def draft(root):
    producer = node('measure', tool='run_pore_analysis', args={
        'properties':'diameters', 'cif_dir':str(root/'structures'), 'output_csv':str(root/'pore.csv'),
    }, outputs=[str(root/'pore.csv')])
    consumer = sandbox(root, 'export', ['measure'], [
        dict(format='csv', input_id='data', units={'df_A':'angstrom'})])
    consumer['input_bindings'] = {'input_files.0.path':dict(step_id='measure',output_index=0)}
    return producer,consumer


def compile_nodes(tmp_path, root, *nodes, existing=()):
    changes = [dict(operation='upsert', step_id=n['step_id'], node=n) for n in nodes]
    result = compile_workflow_changes(changes, _build_default_registry(), tmp_path, root, existing)
    return [change['node'] for change in result.changes]


def test_named_nested_source_preserves_structure_and_is_idempotent(tmp_path):
    root = tmp_path/'runs/tester/conversation'
    producer, consumer = draft(root)
    saved = copy.deepcopy(consumer)
    first, second = compile_nodes(tmp_path, root, producer, consumer)
    assert consumer == saved
    assert second['arguments']['script'] == saved['arguments']['script']
    assert second['input_bindings'] == saved['input_bindings']
    assert second['arguments']['input_files'] == [
        dict(path=str(root/'pore.csv'),input_id='data',format='csv',units={'df_A':'angstrom'})]
    assert compile_nodes(tmp_path, root, second, existing=[first])[0] == second
    assert not root.exists()


def test_multiple_inputs_and_transitive_ancestor(tmp_path):
    root = tmp_path/'runs/tester/conversation'
    producer, consumer = draft(root)
    read = node('verify', tool='read_file', deps=['measure'], args={'path':str(root/'pore.csv')})
    consumer['depends_on'] = ['verify']
    inputs = consumer['arguments']['input_files']
    inputs.insert(0,dict(path=str(root/'provided.csv'),format='csv',input_id='provided'))
    consumer['input_bindings'] = {'input_files.1.path':dict(step_id='measure',output_index=0)}
    built, = compile_nodes(tmp_path,root,consumer,existing=[producer,read])
    actual = built['arguments']['input_files']
    assert actual[0] == inputs[0] and actual[1]['path'] == str(root/'pore.csv')


@pytest.mark.parametrize('problem', [
    'foreign','unrelated','nondict','negative','missing','alias','unknown','bool','other_tool',
    'bad_format','mismatched_units','conflict','extra','malformed','directory','wildcard','changed_script',
])
def test_invalid_bindings_fail_before_execution(tmp_path, problem):
    root = tmp_path/'runs/tester/conversation'
    p,c = draft(root)
    target = 'input_files.0.path'
    binding = c['input_bindings'][target]
    args = c['arguments']
    slot = args['input_files'][0]
    if problem == 'foreign':
        p['arguments']['output_csv'] = str(tmp_path/'other.csv')
        p['expected_outputs'] = [str(tmp_path/'other.csv')]
    if problem == 'unrelated':c['depends_on'] = []
    if problem == 'nondict':args['input_files'][0] = 'name'
    if problem == 'negative':binding['output_index'] = -1
    if problem == 'missing':binding['output_index'] = 1
    if problem == 'alias':c['input_bindings'] = {'input_files.00.path':binding}
    if problem == 'unknown':c['input_bindings'] = {'input_files.1.path':binding}
    if problem == 'bool':binding['output_index'] = False
    if problem == 'other_tool':c['tool']='plot_result_code'
    if problem == 'bad_format':slot['format']='json'
    if problem == 'mismatched_units':slot['units']={'temperature':'K'}
    if problem == 'conflict':slot['path']=str(root/'other.csv')
    if problem == 'extra':binding['json_pointer']='/url'
    if problem == 'malformed':binding['step_id']=[]
    if problem == 'directory':p['expected_outputs']=[dict(kind='directory',path=str(root/'pore.csv'))]
    if problem == 'wildcard':p['expected_outputs']=[str(root/'*.csv')]
    if problem == 'changed_script':args['script']="open('/inputs/missing.csv').read()"
    with pytest.raises(WorkflowContractError):
        compile_nodes(tmp_path,root,c,existing=[p])


@pytest.mark.parametrize('tampered',[False,True])
def test_approved_sandbox_chain_rechecks_bound_artifact(factory,tmp_path,monkeypatch,tampered):
    from agents import registry,workspace
    root=tmp_path/'runs/tester/chain'
    p=sandbox(root,'first',[],[dict(path=str(root/'given.csv'),format='csv',input_id='data')])
    c=sandbox(root,'second',['first'],[dict(format='csv',input_id='data')])
    c['input_bindings']={'input_files.0.path':dict(step_id='first',output_index=0)}
    compiled=compile_nodes(tmp_path, root, p, c)
    rt=factory(compiled,cid='chain')
    monkeypatch.setattr(registry,'get_config',lambda:rt.main.config)
    monkeypatch.setattr(workspace,'get_config',lambda:rt.main.config)
    (root/'given.csv').write_text('df_A\n1.0\n')
    rt.start(1)
    for key in ('first','second'):
        if key == 'second' and tampered:
            (root/'first/artifacts/result.csv').write_text('df_A\n9.0\n')
        rt.tick()
        eventually(lambda:rt.snapshot()['nodes'][key]['status'] in {'failed','succeeded','uncertain'},timeout=25)
        state = rt.snapshot()['nodes'][key]
        if key == 'second' and tampered:
            assert state['status']=='failed' and 'artifact bytes changed' in state['error']
            assert not (root/'second').exists()
        else:
            assert state['status']=='succeeded',state.get('error')
            assert (root/key/'artifacts/result.csv').read_text()=='df_A\n1.0\n'
    if not tampered:
        assert state['analysis_input_proofs'][0]['parameter']=='input_files.0.path'


def test_ambiguous_ancestor_path_and_transitive_mismatched_units(tmp_path):
    root = tmp_path/'runs/tester/chain'
    producer, consumer = draft(root)
    second = dict(producer, step_id='duplicate')
    consumer['depends_on'].append('duplicate')
    with pytest.raises(WorkflowContractError) as error:
        compile_nodes(tmp_path,root,consumer,existing=[producer,second])
    assert 'ambiguous' in error.value.details['reason']

    reader = node('verify',tool='read_file',args={'path':str(root/'pore.csv')},deps=['measure'])
    consumer['depends_on'] = ['verify']
    consumer['arguments']['input_files'][0]['units'] = {'temperature':'K'}
    with pytest.raises(WorkflowContractError,match='unknown producer columns'):
        compile_nodes(tmp_path,root,consumer,existing=[producer,reader])
