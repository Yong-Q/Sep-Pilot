from pathlib import Path

import pytest

from agents.parallel_workflow import conflicts, resources_for
from agents.pore_facts import inspect_pore
from agents.registry import _build_default_registry


def test_pore_inputs_shared_outputs_exclusive(tmp_path):
    def resources(filename):
        path = str(tmp_path/filename)
        return resources_for(dict(tool='run_pore_analysis', arguments=dict(
            cif_dir=str(tmp_path/'structures'), output_csv=path), expected_outputs=[path]), tmp_path, tmp_path)
    left = resources('one.csv')
    assert not any(conflicts(a,b) for a in left for b in resources('two.csv'))
    assert any(conflicts(a,b) for a in left for b in resources('one.csv'))


def test_pore_facts_verify_raw_bytes_outside_csv_dir(tmp_path, monkeypatch):
    from agents import workload_budget
    work = tmp_path/'attempt'
    raw = work/'output/A'
    raw.mkdir(parents=True)
    (raw/'A.res').write_text('A.res 12.12345 8 10')
    (raw/'A.sa').write_text('@ A.sa Unitcell_volume: 900 Density: 0.5 ASA_A^2: 310 ASA_m^2/cm^3: 123 ASA_m^2/g: 246')
    (raw/'A.volpo').write_text('@ A.volpo Unitcell_volume: 900 Density: 0.5 POAV_A^3: 100 POAV_Volume_fraction: 0.1 POAV_cm^3/g: 0.2\nPROBE_OCCUPIABLE___RESULT: A.volpo 0.5 1.4 3000 0.1')
    table = tmp_path/'table.csv'
    table.write_text('cif_name,di_A,df_A,dif_A,density_g_cm3,vsa_m2_cm3,gsa_m2_g,pore_vol_cm3_g,void_fraction\n'
                     f'A,{12.12345:.4f},8,10,0.5,123,246,0.2,0.1\n')
    args = dict(output_csv=str(table), probe_radius=1.4, n_samples=3000)
    receipt = dict(output_csv=str(table), work_dir=str(work), n_mofs=1)
    original = workload_budget.os.open
    attempts = []
    def transient(*a, **kw):
        if str(a[0]) == 'table.csv':
            attempts.append(a[0])
        if str(a[0]) == 'table.csv' and len(attempts)==1:
            raise BlockingIOError
        return original(*a, **kw)
    monkeypatch.setattr(workload_budget.os, 'open', transient)
    facts = inspect_pore(tmp_path, work, args, receipt)
    assert len(attempts) >= 2 and facts['completed'] == 1
    assert facts['rows'][0]['df_A'] == '8' and len(facts['raw_sources']) == 3
    with pytest.raises(ValueError, match='probe radius'):
        inspect_pore(tmp_path, work, dict(args, probe_radius=2.), receipt)
    (raw/'A.res').write_text('A.res 12.12345 9 10')
    with pytest.raises(ValueError, match='df_A'):
        inspect_pore(tmp_path, work, args, receipt)


def test_explicit_memory_reaches_submit_adapter(monkeypatch, tmp_path):
    from agents import registry
    captured = {}
    monkeypatch.setattr(registry.slurm, 'submit_and_return',
                        lambda **args: captured.update(args) or dict(submitted=False))
    tool = _build_default_registry()
    args = dict(command='echo ok', work_dir=str(tmp_path), memory_mb=8192)
    assert not tool.validate_params('submit_job', args)
    tool.execute_dict('submit_job', args)
    assert captured['memory_mb'] == 8192
    assert tool.validate_params('submit_job', dict(args, memory_mb=0))


def test_link_only_export_carries_the_precise_native_input():
    from agents.scientific_review import consumed_pore_steps
    source = {'path':'output.csv','sha256':'source'}
    parent = dict(contract=dict(tool='run_pore_analysis'),status='succeeded',
                  validation_dossier=dict(method_facts=dict(pore_native=dict(source=source))))
    entry = dict(source_path='output.csv',sha256='source')
    table = dict(status='succeeded',result=dict(inputs=[entry]),contract=dict(depends_on=['own']))
    nodes = {'own':parent,'unrelated':parent}
    assert consumed_pore_steps(table,nodes)=={'own'}
    for field in ('source_path','sha256'):
        other = dict(table,result=dict(inputs=[dict(entry,**{field:'other'})]))
        assert not consumed_pore_steps(other,nodes)
    assert not consumed_pore_steps(dict(table,status='pending'),nodes)


def test_csv_schema_and_repair_expose_the_same_native_units():
    from agents.pore_schema import PORE_COLUMNS, DIAMETERS
    from agents.registry import _load_sdk_zeopp, _build_default_registry
    from agents.sandbox_self_correction import _correction_input
    schema = _build_default_registry().tool_schema('run_pore_analysis')
    assert tuple(schema['output_csv_columns']['all']) == PORE_COLUMNS == _load_sdk_zeopp().PORE_COLUMNS
    assert tuple(schema['output_csv_columns']['diameters']) == DIAMETERS
    description = schema['input_schema']['properties']['output_csv']['description']
    full = _correction_input(dict(format='csv',columns=list(PORE_COLUMNS)))['csv_guidance']
    short = _correction_input(dict(format='csv',columns=list(DIAMETERS)))['csv_guidance']
    for key in PORE_COLUMNS:
        assert key in full and key in description
    assert 'POAV_cm^3/g' in full and 'POAV_cm^3/g' in description
    assert 'pore_vol_cm3_g' not in short


def test_pore_marker_shares_the_read_deadline(tmp_path, monkeypatch):
    from agents import workload_budget
    work = tmp_path / 'work'
    raw = work / 'output' / 'A'
    raw.mkdir(parents=True)
    table = tmp_path / 'table.csv'
    paths = []

    def capture(root, batch):
        paths.extend(batch)
        raise BlockingIOError('pending marker')

    monkeypatch.setattr(workload_budget, 'recall_observations', capture)
    with pytest.raises(BlockingIOError):
        inspect_pore(tmp_path, work, {'output_csv': str(table)}, dict(
            output_csv=str(table), work_dir=str(work), n_mofs=1, zeo_command_sha256='b'*64))
    assert {work/'job.done', work/'submit.sh', table, raw/'A.sa', raw/'A.volpo'} <= set(paths)


def test_transient_pore_read_is_not_an_immutable_failure(tmp_path, monkeypatch):
    from agents import pore_facts, result_validation

    def locked(*args):
        raise BlockingIOError('pending marker')

    monkeypatch.setattr(pore_facts, 'inspect_pore', locked)
    node = dict(contract=dict(tool='run_pore_analysis'), result=dict(n_mofs=2))
    with pytest.raises(BlockingIOError):
        result_validation._profile_results(node, tmp_path, {}, [], result_validation.ValidationLimits(),
                                           owned_root=tmp_path)


def test_clean_pore_samples_exclude_unrelated_files_and_keep_source_hashes(tmp_path, monkeypatch):
    from agents import result_validation
    from agents.pore_facts import native_samples
    work = tmp_path / 'attempt'
    raw = work / 'output' / 'A'
    raw.mkdir(parents=True)
    (raw / 'A.res').write_text('A.res 12 8 10')
    (raw / 'A.cif').write_text('unrelated file')
    table = tmp_path / 'table.csv'
    table.write_text('cif_name,di_A,df_A,dif_A\nA,12,8,10\n')
    args = dict(output_csv=str(table), properties='diameters')
    node = dict(contract=dict(tool='run_pore_analysis', arguments=args),
                result=dict(args, work_dir=str(work), n_mofs=1))
    monkeypatch.setattr(result_validation, '_samples', lambda *a: pytest.fail('unnecessary resampling'))
    result = result_validation.build_validation_dossier(node, 'attempt', tmp_path / 'evidence')
    assert result['verdict'] == 'pass'
    native = result['method_facts']['pore_native']
    assert result['samples'] == native_samples(work, native, 'attempt', 1)
    assert result['samples'][0]['sha256'] == native['raw_sources'][0]['sha256']
    assert result['samples'][0]['path'] == 'output/A/A.res'
    assert native_samples(work, native, 'attempt', 0) == []
    assert result['inventory']['file_count'] == 2
