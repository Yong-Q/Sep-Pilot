"""No live scheduler or scientific executable. Validate native evidence projection."""
import hashlib

import pytest

from agents.gcmc_review import _cpu_header, _framework_charges, _model

HEADER = b"""#!/bin/bash
#SBATCH -J test
#SBATCH -p gpu
#SBATCH -n 1
#SBATCH --cpus-per-task=2
#SBATCH --nodelist=gpu2
#SBATCH --mem=4096M
"""
ARGS = dict(nodelist='gpu2', partition='gpu', cpus_per_task=2, memory_mb=4096)
NATIVE = """Hostname: gpu2.local
Pseudo atoms: 2
Pseudo Atom[ 0] Name C_co2
                 Charge=0.700000000    Polarization=0.0
                 Anisotropic factor: 0 Framework-atom: no
Pseudo Atom[ 1] Name C1
                 Charge=0.000000000    Polarization=0.0
                 Anisotropic factor: 0 Framework-atom: yes (charge definition not found)
"""
INPUT = """FrameworkName material
Forcefield GenericMOFs
UseChargesFromCIFFile no
Component 0 MoleculeName methane
            MoleculeDefinition ExampleDefinitions
"""


def test_gcmc_script_is_a_resource_request_not_utilization():
    request = _cpu_header(HEADER + b"echo marker\n#SBATCH --gres=gpu:2\n", ARGS)
    assert request['memory_mb'] == 4096 and request['cpus_per_task'] == 2
    assert request['explicit_gpu_request'] is False
    assert 'not measured' in request['scope']


@pytest.mark.parametrize("script", [
    HEADER + b'#SBATCH --gres=gpu:2\n', HEADER + b'#SBATCH --mem=4096M\n',
    HEADER.replace(b'gpu2',b'gpu3'), HEADER.replace(b'4096M',b'8192M'),
    HEADER.replace(b'-n 1',b'-n 2'), HEADER + b'#SBATCH --gpus=1\n'])
def test_mixed_or_changed_request_cannot_attest_cpu_configuration(script):
    with pytest.raises(ValueError):
        _cpu_header(script, ARGS)


def test_guest_charge_not_used_as_framework_charge():
    assert _framework_charges(NATIVE) == dict(reported_framework_types=1, max_absolute_reported_charge_e=0.)
    changed = NATIVE.replace('Charge=0.000000000','Charge=-0.014')
    assert _framework_charges(changed)['max_absolute_reported_charge_e'] == .014
    assert _framework_charges(NATIVE.replace('atoms: 2','atoms: 3')) is None
    assert _framework_charges(NATIVE.replace('Charge=0.000000000','Charge=nan')) is None
    assert _framework_charges(NATIVE.split('Pseudo Atom[ 1]')[0]) is None


@pytest.mark.parametrize('changed',['input', 'data', 'symlink'])
def test_gcmc_execution_header_must_match_the_attested_case(tmp_path, changed):
    root=tmp_path/'runs/user/conversation'
    work=root/'batch'
    case=work/'CH4/298K/material'
    output=case/'Output/System_0/output.data'
    output.parent.mkdir(parents=True)
    source=case/'simulation.input'
    source.write_text(INPUT)
    output.write_text(NATIVE)
    def fact(p):
        return dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest(), size=p.stat().st_size)
    receipt=dict(case_dir=str(case),native_input=fact(source),data=fact(output))
    def inspect():
        return _model(receipt,work,root,dict(bytes=0,max_bytes=1024**2))
    view=inspect()
    assert view['molecule']=='methane' and not view['use_charges_from_cif']
    assert view['raspa_reported_host']=='gpu2.local'
    if changed=='input':
        source.write_text(INPUT.replace('no','yes'))
    elif changed=='data':
        output.write_text(NATIVE.replace('gpu2','gpu3'))
    else:
        saved=source.rename(root/'moved')
        source.symlink_to(saved)
    with pytest.raises((OSError,ValueError)):
        inspect()


def test_screening_and_correction_declare_the_actual_csv_unit(tmp_path):
    from agents.adsorption_summary import collect_adsorption_summary
    from agents.registry import get_registry
    from agents.sandbox_self_correction import _correction_input
    from tests.test_scoped_screening_tools import _write_result

    work = tmp_path / "batch"
    _write_result(work, "CH4", "A", 0.4, 0.01)
    row, = collect_adsorption_summary(work, ["CH4"], tmp_path / "table.csv",
                                      tmp_path / "summary.md", owned_root=tmp_path)["rows"]
    guidance = _correction_input({"format": "csv", "columns": list(row)})["csv_guidance"]
    description = get_registry().get("analyze_gcmc_screening").description
    assert row["loading_unit"] in guidance and row["loading_unit"] in description
