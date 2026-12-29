"""Run the real GCMC adapter against local model assets and an inert solver stub."""
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from agents import registry, slurm
from agents.gcmc_results import inspect_gcmc_results


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    source = tmp_path / "structures"
    source.mkdir()
    (source / "material.cif").write_text(
        'data_x\n_space_group_name_H-M_alt "P 1"\n_space_group_IT_number 1\n'
        "loop_\n_space_group_symop_operation_xyz\n'x, y, z'\n"
        "_cell_length_a 30\n_cell_length_b 30\n_cell_length_c 30\n"
        "_cell_angle_alpha 90\n_cell_angle_beta 90\n_cell_angle_gamma 90\n"
        "loop_\n_atom_site_label\n_atom_site_type_symbol\n_atom_site_fract_x\n"
        "_atom_site_fract_y\n_atom_site_fract_z\nC1 C 0 0 0\n")
    config = SimpleNamespace(project_root=tmp_path, raspa_path=tmp_path / "raspa")
    monkeypatch.setattr("agents.workspace.session_root", lambda: tmp_path)
    monkeypatch.setattr("agents.workspace.session_dir", lambda *a: tmp_path / "outputs")
    monkeypatch.setattr(registry, "get_config", lambda: config)
    monkeypatch.setattr(slurm, "get_config", lambda: config)
    monkeypatch.setattr(registry, "_register_jobwatch", lambda *a, **k: None)
    monkeypatch.setattr(slurm, "submit_and_return", lambda **k: pytest.fail("unexpected submission"))
    return {"cif_dir": str(source), "output_dir": str(tmp_path / "branch"), "temperature": 298.0,
            "gases": ["CH4"], "pressure": 0.2, "unit_cells": "auto", "electrostatics_method": "Ewald"}


@pytest.mark.parametrize("gas", ["CO", "CO2", "H2O", "unreviewed"])
def test_mixed_batch_cannot_drop_framework_charges(inputs, gas):
    result = registry._exec_gcmc_batch(dict(inputs, gases=["CH4", gas]))
    assert result["error_code"] == "FRAMEWORK_CHARGES_REQUIRED"


def test_neutral_isotherm_keeps_input_and_method(inputs, monkeypatch):
    source = str(Path(inputs["cif_dir"]) / "material.cif")
    monkeypatch.setattr(slurm, "_find_charged_cif", lambda path: pytest.fail("unexpected sibling lookup"))
    monkeypatch.setattr(slurm, "submit_gcmc_isotherm", lambda **k: k)
    result = registry._exec_gcmc_isotherm({"cif": source, "gas": "CH4", "electrostatics_method": "Wolf"})
    assert result["cif_path"] == source and result["charge_method"] == "Wolf"


def test_neutral_preset_is_not_enough_if_site_model_changes():
    composition = slurm._raspa_composition("GenericMOFs", "methane", "ExampleDefinitions")
    assert slurm.permits_uncharged_framework("CH4", composition=composition)
    rows = composition.files["pseudo_atoms.def"].splitlines()
    index = next(i for i, row in enumerate(rows) if row.split()[:1] == [b"CH4"])
    tokens = rows[index].split()
    tokens[6] = b"0.10"
    rows[index] = b" ".join(tokens)
    composition.files["pseudo_atoms.def"] = b"\n".join(rows)
    assert not slurm.permits_uncharged_framework("CH4", composition=composition)


@pytest.mark.parametrize("silent_failure,long_footer", [(True,False), (False,False), (False,True)])
def test_batch_shell_and_native_receipt(inputs, tmp_path, monkeypatch, silent_failure, long_footer):
    executable = tmp_path / "raspa/bin/simulate"
    executable.parent.mkdir(parents=True)
    executable.write_text("#!/bin/bash\n" + (
        "echo 'ERROR in cif-file: no proper space group definition found' >&2\nexit 0\n"
        if silent_failure else
        "cat > Output/System_0/example.data <<'EOF'\n"
        "Number of unitcells [a]: 1\nNumber of unitcells [b]: 1\nNumber of unitcells [c]: 1\n"
        "Framework-atom: yes (charge definition not found)\n"
        "Average loading absolute [mol/kg framework] 0.0 +/- 0.0\nSimulation finished\nEOF\n"))
    if long_footer:
        with executable.open("a") as script:
            script.write("head -c 131073 /dev/zero | tr '\\0' 'x' >> Output/System_0/example.data\n")
    executable.chmod(0o700)
    monkeypatch.setattr(slurm, "submit_and_return", lambda **k: dict(k, submitted=True, job_id="42"))
    source = Path(inputs["cif_dir"]) / "material.cif"
    original = source.read_bytes()
    result = registry._exec_gcmc_batch(inputs)
    assert result.get("submitted"), result
    root = Path(result["work_dir"])
    case = root / "CH4" / "298.0K" / "material"
    staged = case / source.name
    assert source.read_bytes() == original
    assert '_symmetry_space_group_name_H-M "P 1"' in staged.read_text()
    assert "_symmetry_equiv_pos_as_xyz" in staged.read_text()
    shell = subprocess.run(["bash", "-c", result["command"]], cwd=root,
        env={"PATH": "/usr/bin:/bin", "SLURM_JOB_ID": "42", "PYTHONDONTWRITEBYTECODE": "1"},
        timeout=10, capture_output=True, text=True)
    if silent_failure:
        assert shell.returncode and "no proper space group" in shell.stderr
        assert not (root / "job.done").exists()
        return
    assert not shell.returncode, shell.stderr
    assert (root / "job.done").read_text().strip() == "42"
    assert "UseChargesFromCIFFile no" in " ".join((case / "simulation.input").read_text().split())

    def inspect():
        return inspect_gcmc_results(root, "run_gcmc_batch", inputs, native_receipt=result)

    validation = registry._exec_validate_gcmc({"work_dir": str(root)})
    assert validation["validation_passed"] and validation["total_pressure_points"] == 1, validation
    assert len(validation["warnings"]) == 1  # zero loading is a diagnostic
    report = inspect()
    assert report["all_cases_passed"], report["cases"]
    staged.write_bytes(staged.read_bytes().replace(b"C1 C 0 ", b"C1 C 0.1 "))
    assert not inspect()["all_cases_passed"]


def test_no_empty_pass_and_missing_batch_case_is_visible(tmp_path):
    def validate():
        return registry._exec_validate_gcmc({"work_dir": str(tmp_path)})
    result = validate()
    assert not result["validation_passed"] and result["total_pressure_points"] == 0
    (tmp_path / "CH4" / "298K" / "missing").mkdir(parents=True)
    result = validate()
    assert not result["validation_passed"] and result["total_pressure_points"] == 1


def test_isotherm_charge_requirement_and_native_failure(tmp_path):
    case = tmp_path / "P_1.00e+05"
    output = case / "Output/System_0"
    output.mkdir(parents=True)
    (case / "simulation.input").write_text(
        "FrameworkName x\nUseChargesFromCIFFile yes\nComponent 0 MoleculeName CO2\n"
        "MoleculeDefinition TraPPE\nForcefield GenericMOFs\n")
    cif = case / "x.cif"
    cif.write_text("data_x\n")
    data = output / "one.data"
    data.write_text("Simulation finished\nAverage loading absolute [mol/kg framework] 0.01 +/- 0.02\n")
    def valid():
        return registry._exec_validate_gcmc({"work_dir": str(tmp_path)})["validation_passed"]
    assert not valid()
    cif.write_text("data_x\nloop_\n_atom_site_label\n_atom_site_charge\nC 0.0\n")
    assert valid()
    data.write_text("Simulation finished\nAverage loading absolute [mol/kg framework] nan +/- 0.02\n")
    assert not valid()


def test_parallel_lease_recall_has_one_deadline(tmp_path, monkeypatch):
    import time
    from agents import workload_budget
    files = [tmp_path / name for name in ("simulation.input", "one.data")]
    for path in files:
        path.write_text("owned")
    opened = set()
    now = [0.]
    original = workload_budget.os.open
    def leased(name, flags, **kwargs):
        if name in ("simulation.input", "one.data") and now[0] < 44:
            opened.add(name)
            raise BlockingIOError
        return original(name, flags, **kwargs)
    def sleep(delay):
        assert opened == {"simulation.input", "one.data"}
        now[0] += delay
    monkeypatch.setattr(workload_budget.os, "open", leased)
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    monkeypatch.setattr(time, "sleep", sleep)
    with pytest.raises(BlockingIOError):
        workload_budget.recall_observations(tmp_path, files, timeout=3)
    assert now[0] == 3
    workload_budget.recall_observations(tmp_path, files)
    assert 44 <= now[0] < 45


@pytest.mark.parametrize("version,consistent,attested", [
    ("2.0.48", True, True), ("2.0.48", False, False), ("2.0.49", True, False), ("", True, False),
])
def test_raw_plus_minus_is_not_a_standard_deviation(tmp_path, version, consistent, attested):
    import csv
    import math
    from agents.adsorption_summary import collect_adsorption_summary

    root = tmp_path / "batch"
    case = root / "CH4/298K/material"
    output = case / "Output/System_0"
    output.mkdir(parents=True)
    (case / "simulation.input").write_text(
        "FrameworkName material\nComponent 0 MoleculeName methane\n"
        "NumberOfCycles 1000\nNumberOfInitializationCycles 2000\nExternalTemperature 298\n"
        "ExternalPressure 100000\nForcefield GenericMOFs\nMoleculeDefinition ExampleDefinitions\n")
    raw = 2.776 * math.sqrt(0.5) if consistent else 0.1
    evidence = (f"RASPA {version}\nNumber of molecules:\nComponent 0 [methane]\n"
        + "".join(f"Block[ {i}] {i+1:.5f} [-]\n" for i in range(5))
        + f"Average loading absolute [mol/kg framework] 3.00 +/- {raw} [-]\nSimulation finished\n")
    (output / "branch.data").write_text(evidence)
    table, notes = tmp_path / "result.csv", tmp_path / "summary.md"
    result = collect_adsorption_summary(root, ["CH4"], table, notes, owned_root=tmp_path)
    with table.open() as stream:
        row = next(csv.DictReader(stream))
    assert float(row["CH4_raw_error_mol_kg"]) == float(row["CH4_std_mol_kg"]) == raw
    assert row["CH4_error_kind"] == result["rows"][0]["CH4_error_kind"]
    expected = "95% CI half-width (RASPA 2.0.48, 5 blocks)" if attested else "native_plus_minus_unspecified"
    assert row["CH4_error_kind"] == expected and expected in notes.read_text()
    assert "Do not interpret" in result["uncertainty_scope"]


@pytest.mark.parametrize("fallback", [False, True])
def test_node_local_raspa_verifier_still_checks_every_staged_asset(tmp_path, fallback):
    model = slurm._raspa_composition("GenericMOFs", "methane", "ExampleDefinitions")
    work = tmp_path / "job files"
    slurm.stage_raspa_local_files(work, "GenericMOFs", "methane", "ExampleDefinitions", composition=model)
    check = slurm.stage_raspa_local_shell(compositions=[model])
    if fallback:
        check = check.replace("/usr/bin/python3", "/absent-local/python3")
    prefix = "set -euo pipefail\nFORCEFIELD=GenericMOFs\nGAS=methane\nGAS_DEF=ExampleDefinitions\n"

    def verify():
        return subprocess.run(["bash", "-c", prefix + check], cwd=work, capture_output=True,
            env={"PATH": "/usr/bin:/bin", "WORK_DIR": str(work), "PYTHONHOME": "/invalid"},
            text=True, timeout=10)

    assert verify().returncode == 0
    (work / "pseudo_atoms.def").write_bytes(b"changed")
    invalid = verify()
    assert invalid.returncode != 0 and "verification failed" in invalid.stderr
