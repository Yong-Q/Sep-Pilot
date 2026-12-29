"""Keep the script copied to Slurm and the independent native parser in agreement."""
import csv
import importlib.util
from pathlib import Path

import pytest

from agents.cdft_result_facts import _outputs, collected_cdft_row_errors


@pytest.fixture
def collector():
    path = Path(__file__).resolve().parents[1]/'tools/cdft/cDFT_Initialization/collect_cdft_results.py'
    spec = importlib.util.spec_from_file_location('standalone_cdft_collector', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('start', [0, 1])
@pytest.mark.parametrize('gases', [['Xe'], ['Kr', 'H2']])
def test_collect_peak_ratios_and_reject_tampering(collector, tmp_path, start, gases):
    work = tmp_path/'input_dir'/'COF'
    work.mkdir(parents=True)
    raw = 'Molecule Average_density(mol/L) Max_density/bulk\n'
    raw += ''.join(f'{i+start} 0.5 ({100/len(gases)}%) {i+1}.5e1\n' for i in range(len(gases)))
    (work/'output.dat').write_text(raw)
    (work/'hr.dat').write_text('0 0.42\n1 0.19\n')
    collector.collect_results(tmp_path, gases)
    with (tmp_path/'results.csv').open() as stream:
        row, = csv.DictReader(stream)
    quality = dict(expected_materials_verified=True, expected_materials=['COF'],
                   materials={'COF':dict(output_facts=_outputs(raw.encode(),gases),
                                         henry_mol_L_atm=dict(zip(gases,[.42,.19])))})
    for i,gas in enumerate(gases):
        col = gas+'_max_density_over_bulk_dimensionless'
        assert float(row[col]) == 15+10*i
        assert not collected_cdft_row_errors([row],quality,gases)
        for value in ('', 'nan', '0', '12345'):
            assert collected_cdft_row_errors([{**row,col:value}],quality,gases)
        row.pop(col)
    assert not collected_cdft_row_errors([row],quality,gases)  # legacy table


@pytest.mark.parametrize('title,value', [
    ('Peak_mol_L','7'), ('Max_density/bulk','-1'), ('Max_density/bulk','2 3'),
    ('Max_density/bulk','inf'), ('Max_density/bulk','1e999'), ('Max_density/bulk','')])
def test_no_peak_imputation(collector,tmp_path,title,value):
    work = tmp_path/'input_dir'/'COF'
    work.mkdir(parents=True)
    raw = f'Molecule Average_density(mol/L) {title}\n1 0.1 (100%) {value}\n'
    (work/'output.dat').write_text(raw)
    row, = collector.collect_results(tmp_path,['CH4'])
    assert row['CH4_max_density_over_bulk_dimensionless'] == ''
    assert row['CH4_density_mol_L'] == .1


@pytest.mark.parametrize('suffix', ['', ' extra text'])
def test_correction_exposes_only_exact_table_structure(suffix):
    from agents.plot_input_adapter import describe
    from agents.sandbox_self_correction import _correction_input

    raw = ('private prompt\nMolecule  Average_density(mol/L)  Max_density/bulk' + suffix
           + '\n1 0.0357 (100%) 29.249\n').encode()
    _, audit = describe(raw, {'path':'/private/output.dat','format':'text','input_id':'T1'}, 1)
    item = _correction_input(audit)
    assert ('observed_table_layout' in item) is (not suffix)
    if not suffix:
        assert len(item['observed_table_layout']['fields']) == 4
    for secret in ('private', '29.249', '0.0357', 'extra text'):
        assert secret not in str(item)
