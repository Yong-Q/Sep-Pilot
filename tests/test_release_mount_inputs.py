from pathlib import Path

import pytest

from agents.workflow_patch import canonical_arguments, WorkflowContractError
from agents.workflow_compiler import compile_dataflow_bindings
from agents.registry import get_registry


@pytest.fixture
def mounted(tmp_path):
    project = tmp_path / 'app'
    shared = tmp_path / 'persist'
    project.mkdir()
    owned = shared / 'user' / 'conv'
    owned.mkdir(parents=True)
    (project/'runs').symlink_to(shared, target_is_directory=True)
    return project, owned


@pytest.mark.parametrize('prefix', ['relative', 'absolute', 'basename'])
def test_mounted_session_inputs_share_canonical_producer_path(mounted, prefix):
    project, owned = mounted
    raw = Path('runs/user/conv/atoms.csv')
    if prefix == 'absolute':
        raw = project / raw
    elif prefix == 'basename':
        raw = Path(raw.name)
    args = {'input_files':[{'path':str(raw)}]}
    actual = canonical_arguments(args, project, owned)
    assert actual['input_files'][0]['path'] == str(owned/'atoms.csv')
    assert args['input_files'][0]['path'] == str(raw)


@pytest.mark.parametrize('tail', ['../other/atoms.csv', 'nested/atoms.csv', '../conv/atoms.csv'])
def test_mounted_session_does_not_follow_untrusted_tail(mounted, tail):
    project, owned = mounted
    (owned / 'nested').symlink_to(owned, target_is_directory=True)
    args = canonical_arguments({'input_files':[{'path':'runs/user/conv/'+tail}]},project,owned)
    node = dict(step_id='a', tool='run_analysis_sandbox', agent='analyst',arguments=args,depends_on=[])
    with pytest.raises(WorkflowContractError,match='owned by this conversation'):
        compile_dataflow_bindings([dict(operation='upsert',step_id='a',node=node)],get_registry(),project,owned)


@pytest.mark.parametrize('mode', ['valid', 'altered', 'foreign', 'missing', 'symlink', 'failed'])
def test_pore_table_read_is_specific_to_each_consumer(tmp_path,mode):
    import hashlib
    from agents.output_contract import artifact_fact
    from agents.prerequisite_files import read_pore_prerequisites

    root = tmp_path/'u/c'
    root.mkdir(parents=True)
    table = (tmp_path if mode=='foreign' else root)/'p.csv'
    table.write_text('cif_name,di_A\nexample,10\n')
    if mode=='symlink':
        link=root/'alias.csv'
        link.symlink_to(table)
        table=link
    node={'contract':{'tool':'run_pore_analysis'}, 'status':'failed' if mode=='failed' else 'succeeded',
          'artifacts':{} if mode=='missing' else {str(table):artifact_fact(str(table),root)}}
    state={'username':'u','conv_id':'c','nodes':{'p':node,'inspect':{
        'contract':{'tool':'read_file','depends_on':['p']},'status':'succeeded'}}}
    consumer={'tool':'run_gcmc_batch','depends_on':['p','inspect']}
    if mode=='altered':
        table.write_text('changed')
    if mode!='valid':
        with pytest.raises((ValueError,PermissionError,OSError)):
            read_pore_prerequisites(root,state,consumer)
        return
    result=read_pore_prerequisites(root,state,consumer)
    assert len(result)==1 and result[0]['sha256']==hashlib.sha256(table.read_bytes()).hexdigest()
    assert read_pore_prerequisites(root,state,dict(consumer,depends_on=[]))==[]
    assert read_pore_prerequisites(root,state,dict(consumer,tool='read_file'))==[]


def test_local_schema_constant_enforces_fixed_scientific_setting():
    from agents.plot_sandbox import validate_output_schema
    from jsonschema import Draft7Validator
    rule={'type':'object','properties':{'limit':{'type':'number','const':0.125}},'required':['limit']}
    validate_output_schema({'format':'json','json_schema':rule})
    assert Draft7Validator(rule).is_valid({'limit':0.125})
    assert not Draft7Validator(rule).is_valid({'limit':1.25})
    for value in (True, '1', {'$ref':'file:///x'}, [1], None, float('nan')):
        with pytest.raises(ValueError):
            validate_output_schema({'format':'json','json_schema':{'type':'number','const':value}})
