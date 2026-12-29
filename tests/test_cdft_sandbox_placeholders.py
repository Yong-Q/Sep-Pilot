"""Compiler and receipt binding share one managed cDFT result identity."""
import copy

import pytest

from agents.workflow_patch import (WorkflowContractError, complete_compute_contract,
                                   resolve_workflow_placeholders)
from tests.test_cdft_pipeline_compilation import case, compile_case


def sandbox(field='output_dir', filename='results.csv'):
    return {'step_id':'export', 'operation':'upsert', 'node':{
        'step_id':'export', 'agent':'analyst', 'tool':'run_analysis_sandbox',
        'depends_on':['adsorb'], 'expected_outputs':['{session}/analysis/artifacts/report.csv'],
        'arguments':{'input_files':[{'path':f'{{adsorb.{field}}}/{filename}', 'input_id':'cdft',
                                    'format':'csv', 'units':{'CH4_density_mol_L':'mol/L'}}],
                     'output_dir':'{session}/analysis', 'network_access':False,
                     'declared_outputs':[{'name':'report.csv','format':'csv','min_rows':1,
                                          'required_columns':['value']}],
                     'script':"print('{adsorb.output_dir}/results.csv')"}}}


@pytest.mark.parametrize('field',['job_work_dir','output_dir'])
@pytest.mark.parametrize('action',['submit','pipeline'])
def test_exact_result_resolves_to_same_managed_output(tmp_path,field,action):
    root,producer,changes=case(tmp_path)
    producer['arguments']['action']=action
    producer['arguments']['job_work_dir']='{session}/batch'
    producer['arguments'].pop('output')
    producer['expected_outputs']=[]
    changes.append(sandbox(field))
    before=copy.deepcopy(changes)
    compiled=compile_case(tmp_path,changes)
    assert changes==before
    nodes={c['step_id']:c['node'] for c in compiled.changes}
    args=nodes['export']['arguments']
    assert args['input_files'][0]['path']==nodes['adsorb']['expected_outputs'][0]['path']==str(root/'batch/results.csv')
    assert args['script']==before[1]['node']['arguments']['script']


@pytest.mark.parametrize('explicit',[False,True])
def test_existing_step_uses_declared_output_or_shared_default(tmp_path,explicit):
    root,producer,_=case(tmp_path)
    producer['arguments']['action']='submit'
    producer['arguments'].pop('job_work_dir')
    if not explicit:
        producer['arguments'].pop('output')
    expected=complete_compute_contract(producer,'adsorb',tmp_path,root)['expected_outputs'][0]['path']
    result=resolve_workflow_placeholders([sandbox()],root,[producer])
    assert result[0]['node']['arguments']['input_files'][0]['path']==expected


def test_reference_needs_direct_dependency_and_never_resolves_unknown_files(tmp_path):
    root,producer,_=case(tmp_path)
    consumer=sandbox()
    consumer['node']['depends_on']=[]
    with pytest.raises(WorkflowContractError) as exc:
        resolve_workflow_placeholders([consumer],root,[producer])
    assert exc.value.details['source_step']=='adsorb'
    with pytest.raises(WorkflowContractError) as exc:
        resolve_workflow_placeholders([sandbox(filename='other.csv')],root,[producer])
    assert 'job_work_dir' in exc.value.details['next_action']
    producer['arguments']['action']='inputs'
    with pytest.raises(WorkflowContractError):
        resolve_workflow_placeholders([sandbox()],root,[producer])
