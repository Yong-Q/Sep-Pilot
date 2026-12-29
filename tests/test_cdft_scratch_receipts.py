"""Local storage integration with a fixture executable and the real collector."""

import json
from pathlib import Path
import shutil
import pytest
from tools.cdft.cDFT_Initialization import cdft_scratch as scratch


@pytest.mark.skipif(
    not shutil.which("rsync"), reason="rsync required for local scratch"
)
@pytest.mark.parametrize("missing", [False, True])
def test_local_batch_compatible_and_cleanup_after_publication(
    tmp_path, monkeypatch, missing
):
    source = tmp_path / "input"
    source.mkdir()
    (source / "A.dat").write_text("Temperature(K)\n298\nKind_of_gas\n1\n")
    work = tmp_path / "shared"
    work.mkdir()
    local = tmp_path / "scratch"
    local.mkdir()
    exe = tmp_path / "test-solver"
    exe.write_text(
        """#!/bin/sh
printf 'Pressure of bulk: .98 atm\nMolecule Average_density(mol/L) Max_density/bulk\n1 1.2 (100%%) 22\n total density: .0007226\n' >output.dat
printf '298 unit:mol/(L*atm)\n0 1.3\n' >hr.dat
"""
    )
    exe.chmod(0o700)
    collector = Path(scratch.__file__).with_name("collect_cdft_results.py")
    if missing:
        collector = tmp_path / "empty.py"
        collector.write_text("pass")
    monkeypatch.setattr(scratch, "filesystem_type", lambda _: "xfs")
    plan = scratch.prepare_job(
        work_dir=work,
        input_dat_dir=source,
        executable=exe,
        job_id="42",
        workers=1,
        memory_mb=256,
        policy=dict(enabled=True, root=str(local), capacity_mb=16, reserve_mb=0),
    )
    result = scratch.run_prepared(
        plan, gases=["N2"], collect_script=collector, timeout=10
    )
    batch = json.loads((work / "batch_execution.json").read_text())
    case = json.loads((work / "input_dir/A/execution.json").read_text())
    assert batch["outcomes"] == {"A.dat": case} and batch["expected_materials"] == ["A"]
    assert result["exit_code"] == batch["exit_code"] == int(missing)
    assert result["cleanup_done"] == (not missing)
    assert Path(plan["scratch"]).exists() == missing
    if not missing:
        assert "1.2" in (work / "results.csv").read_text()
