"""A consumer must actually read the upstream bytes before invoking a solver."""
import hashlib
import pytest
from tests.test_parallel_workflow import factory, node, eventually
from agents.output_contract import artifact_fact


@pytest.mark.parametrize('change', [False,True])
def test_dispatch_observes_pore_table_before_tool_entry(factory,tmp_path,change):
    table = tmp_path/'runs/tester/c1/void.csv'
    cif = tmp_path/'cell.cif'
    cif.write_text('data_test')
    pore=node('geometry',tool='run_pore_analysis',args={'cif_path':str(cif),'output_csv':str(table)},outputs=[str(table)])
    use=node('sample',tool='run_gcmc_isotherm',deps=['geometry'],args={
        'gas':'CO2','cif':str(cif),'temperature':298,'pressure_start':1,'pressure_end':1,'n_pressure_points':1})
    use['agent']='adsorption'
    from agents.workflow_patch import complete_compute_contract
    use=complete_compute_contract(use,'sample',tmp_path,table.parent)
    rt=factory([pore,use])
    calls=[]
    def observe(args):
        calls.append(rt.snapshot()['nodes']['sample'].get('prerequisite_file_reads'))
        return {'submitted':True,'job_id':'531','work_dir':str(rt.root)}
    rt.main.registry.get('run_gcmc_isotherm').execute=observe
    rt.start(1)
    claim=rt.store.claim(rt.workflow_id,'geometry')
    table.write_text('cif_name,di_A\ncell,5.2\n')
    rt.store.update(rt.workflow_id,'geometry',claim['token'],{
        'status':'succeeded','phase':'finish','artifacts':{str(table):artifact_fact(str(table),rt.root)}},release=True)
    if change:
        table.write_text('changed after approval')
    rt.tick()
    eventually(lambda:rt.snapshot()['nodes']['sample']['status'] in {'waiting_jobs','failed','uncertain'})
    final=rt.snapshot()['nodes']['sample']
    if change:
        assert not calls and final['status']=='failed' and 'pore CSV changed' in final['error']
    else:
        assert final['status']=='waiting_jobs',final.get('error')
        assert len(calls)==1 and calls[0][0]['sha256']==hashlib.sha256(table.read_bytes()).hexdigest()
        assert final['prerequisite_read_token']==final['token']


def test_native_pressure_sweep_can_reach_approved_runtime_without_submission(factory,tmp_path):
    from agents.workflow_patch import complete_compute_contract
    cif=tmp_path/'input.cif'
    cif.write_text('data_example')
    curve=node('sweep',tool='run_gcmc_isotherm',args=dict(cif=str(cif),gas='CO2',temperature=298,
        pressure_start=.1,pressure_end=1,n_pressure_points=4,cycles=1000))
    curve['agent']='adsorption'
    compiled=complete_compute_contract(curve,'sweep',tmp_path,tmp_path/'runs/tester/c1')
    rt=factory([compiled])
    rt.start(1)
    current=rt.snapshot()['nodes']['sweep']
    assert current['status']=='pending' and len(current['contract']['expected_outputs'])==4
