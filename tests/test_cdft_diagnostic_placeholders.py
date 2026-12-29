"""cDFT managed diagnostics need the direct producer and a current checksum."""

import hashlib
from pathlib import Path

import pytest

from agents.workflow_input_contracts import bind_cdft_analysis_files
from agents.workflow_patch import WorkflowContractError, resolve_workflow_placeholders
from tests.test_cdft_pipeline_compilation import case, compile_case
from tests.test_cdft_sandbox_placeholders import sandbox


@pytest.mark.parametrize("field", ["output_dir", "job_work_dir"])
@pytest.mark.parametrize(
    "filename", ["solver.log", "output.dat", "hr.dat", "input.dat", "execution.json"]
)
def test_raw_diagnostics_use_job_anchor_not_custom_result_path(tmp_path, field, filename):
    root, producer, changes = case(tmp_path)
    consumer = sandbox(field, "input_dir/sample-04/" + filename)
    consumer["node"]["arguments"]["input_files"][0].update(format="text", units={})
    changes.append(consumer)
    compiled = compile_case(tmp_path, changes)
    nodes = {c["step_id"]: c["node"] for c in compiled.changes}
    args = nodes["export"]["arguments"]
    base = Path(nodes["adsorb"]["arguments"]["job_work_dir"])
    assert args["input_files"][0]["path"] == str(base / "input_dir/sample-04" / filename)
    assert nodes["adsorb"]["expected_outputs"][0]["path"] == str(root / "results.csv")
    assert args["script"] == consumer["node"]["arguments"]["script"]


@pytest.mark.parametrize(
    "path",
    [
        "input_dir/../solver.log",
        "input_dir/./input.dat",
        "input_dir/a/b/solver.log",
        "input_dir//solver.log",
        "input_dir/a/secret.py",
        "input_dir/a/density.dat",
        "input_dir/{other}/output.dat",
        "/input_dir/a/solver.log",
    ],
)
def test_alias_never_grants_undocumented_material_access(tmp_path, path):
    root, producer, _ = case(tmp_path)
    with pytest.raises(WorkflowContractError):
        resolve_workflow_placeholders([sandbox("output_dir", path)], root, [producer])


@pytest.mark.parametrize("problem", ["valid", "dependency", "attempt", "terminal", "sha", "symlink"])
def test_automatic_root_keeps_runtime_proof_checks(tmp_path, problem):
    root, producer, changes = case(tmp_path)
    producer["arguments"].pop("job_work_dir")
    producer["arguments"].pop("output")
    producer["expected_outputs"] = []
    consume = sandbox(filename="input_dir/s-1/solver.log")
    consume["node"]["arguments"]["input_files"][0].update(format="text", units={})
    if problem == "dependency":
        consume["node"]["depends_on"] = []
        with pytest.raises(WorkflowContractError):
            resolve_workflow_placeholders([consume], root, [producer])
        return
    compiled = compile_case(tmp_path, changes + [consume])
    nodes = {c["step_id"]: c["node"] for c in compiled.changes}
    args = nodes["export"]["arguments"]
    actual = Path(nodes["adsorb"]["arguments"]["job_work_dir"]) / "data" / "stamp"
    target = actual / "input_dir/s-1/solver.log"
    target.parent.mkdir(parents=True)
    evidence = target.parent / "other.log" if problem == "symlink" else target
    evidence.write_bytes(b"start minimization\n0.1\n0.1\n")
    if problem == "symlink":
        target.symlink_to(evidence)
    digest = hashlib.sha256(evidence.read_bytes()).hexdigest()
    native = dict(
        work_dir=str(actual), materials={"s-1": {"artifacts": {str(target): {"sha256": digest}}}}
    )
    state = dict(
        contract=nodes["adsorb"],
        status="succeeded",
        node_verification=True,
        job_ids=["42"],
        jobs_confirmed_terminal=problem != "terminal",
        attempt_id="current",
        result={"job_id": "42", "work_dir": str(actual)},
        validation_dossier=dict(
            verdict="pass",
            attempt_id="old" if problem == "attempt" else "current",
            method_facts={"cdft_native": native},
        ),
    )
    source = args["input_files"][0]
    if problem == "sha":
        source["expected_sha256"] = "0" * 64
    before = source.copy()
    proofs = bind_cdft_analysis_files(nodes["export"], {"adsorb": state}, args)
    if problem == "valid":
        assert len(proofs) == 1 and source["path"] == str(target) and source["expected_sha256"] == digest
    else:
        assert not proofs and source == before
