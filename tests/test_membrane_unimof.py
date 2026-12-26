"""Regression tests for the optional, externally hosted Uni-MOF adapter."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from tools import membrane_unimof as adapter


@pytest.mark.parametrize("paths", [[], None, "test.cif", ["relative.cif"]])
def test_require_explicit_cif_paths(paths):
    with pytest.raises(ValueError, match="CIF"):
        adapter._paths({"cif_paths": paths})


def test_reject_duplicate_paths(tmp_path):
    path = tmp_path / "input.cif"
    path.touch()
    alias = tmp_path / "alias.cif"
    alias.symlink_to(path)
    with pytest.raises(ValueError, match="Duplicate"):
        adapter._paths({"cif_paths": [str(path), str(alias)]})


@pytest.mark.parametrize("ethylene,ethane", [(0.0, 3.0), (1.0, -0.25), (1.0, 0.0)])
def test_nonphysical_predictions_are_retained_and_excluded(ethylene, ethane):
    row = adapter._pair("sample.cif", ethylene, ethane)
    assert row["q_C2H4"] == ethylene and row["q_C2H6"] == ethane
    assert row["adsorption_ratio"] is None
    assert row["rejection_reason"] == "nonpositive_predicted_uptake"


def test_bad_checkpoint_rejected_before_loading_model(tmp_path):
    path = tmp_path / "input.cif"
    path.touch()
    run = tmp_path / "NEW_Molecule" / adapter.CAMPAIGN / "runs" / adapter.BUDGET
    run.mkdir(parents=True)
    (run / "checkpoint_best.pt").write_bytes(b"wrong weights")
    with pytest.raises(ValueError, match="bundle mismatch: checkpoint_best.pt"):
        adapter.run({"root": str(tmp_path)}, {"cif_paths": [str(path)]}, tmp_path)


@pytest.mark.skipif(not os.getenv("UNIMOF_REFERENCE_ROOT"), reason="requires the external Uni-MOF bundle")
def test_reference_cif_predictions(tmp_path):
    """Run under the Uni-Core interpreter against archived CPU/GPU parity values."""
    root = os.environ["UNIMOF_REFERENCE_ROOT"]
    source = Path(os.environ["UNIMOF_REFERENCE_CIFS"])
    paths = [str(source / f"linker110_C_linker{i}_C_sod_relaxed.cif") for i in (46, 53)]
    proc = subprocess.run(
        [os.environ["UNIMOF_REFERENCE_PYTHON"], "-c",
         "from pathlib import Path; from tools.membrane_unimof import run; "
         "import json, sys; root, paths, out = json.load(sys.stdin); "
         "print(json.dumps(run(dict(root=root), dict(cif_paths=paths), Path(out))))"],
        cwd=Path(__file__).resolve().parents[1],
        input=json.dumps([root, paths, str(tmp_path)]), text=True,
        capture_output=True, timeout=180,
    )
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout.splitlines()[-1])
    json.dumps(result, allow_nan=False)
    assert [row["cif_path"] for row in result["predictions"]] == paths
    archived = [(1.15474844, 12.84150505), (1.14086640, 12.86364746)]
    for row, (ethylene, ethane) in zip(result["predictions"], archived):
        assert row["q_C2H4"] == pytest.approx(ethylene, abs=1e-4)
        assert row["q_C2H6"] == pytest.approx(ethane, abs=1e-4)
        assert row["adsorption_ratio"] == pytest.approx(ethylene / ethane, abs=1e-5)
