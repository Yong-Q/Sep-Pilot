from hashlib import sha256

import pytest

from agents.workflow_input_contracts import bind_cdft_analysis_files


@pytest.mark.parametrize(
    "change",
    [
        "valid",
        "attempt",
        "job",
        "checksum",
        "duplicate",
        "wrong_tool",
        "existing",
        "unverified",
        "path",
    ],
)
def test_cdft_managed_csv_handoff(tmp_path, change):
    root = tmp_path / "science"
    work = root / "job_1"
    work.mkdir(parents=True)
    target = work / "results.csv"
    target.write_bytes(b"MOF,density\nA,1.0\n")
    digest = sha256(target.read_bytes()).hexdigest()
    node = dict(
        status="succeeded",
        jobs_confirmed_terminal=True,
        node_verification=True,
        job_ids=["12"],
        attempt_id="a",
        result=dict(work_dir=str(work), job_id="12"),
        contract=dict(
            tool="run_cdft", arguments=dict(action="submit", job_work_dir=str(root))
        ),
        validation_dossier=dict(
            verdict="pass",
            attempt_id="a",
            method_facts=dict(
                cdft_native=dict(work_dir=str(work), collected_csv_sha256=digest)
            ),
        ),
    )
    source = dict(path=str(root / "results.csv"))
    if change == "attempt":
        node["attempt_id"] = "b"
    if change == "job":
        node["job_ids"] = ["13"]
    if change == "checksum":
        source["expected_sha256"] = "0" * 64
    if change == "existing":
        (root / "results.csv").write_text("old")
    if change == "unverified":
        node["node_verification"] = False
    if change == "path":
        source["path"] = str(root / "a" / ".." / "results.csv")
    states = {"one": node}
    if change == "duplicate":
        states["two"] = node
    contract = dict(
        tool="run_analysis_sandbox" if change != "wrong_tool" else "other",
        depends_on=list(states),
    )
    original = source.copy()
    proofs = bind_cdft_analysis_files(contract, states, dict(input_files=[source]))
    if change == "valid":
        assert source == dict(path=str(target), expected_sha256=digest)
        assert proofs[0]["source_step"] == "one"
    else:
        assert proofs == [] and source == original


@pytest.mark.parametrize(
    "change", ["valid", "old_job", "different_file", "mismatch", "existing"]
)
def test_superseded_explicit_cdft_path_needs_exact_repair_evidence(tmp_path, change):
    base = tmp_path / "work"
    actual = base / "job"
    actual.mkdir(parents=True)
    target = actual / "results.csv"
    target.write_bytes(b"csv")
    original = tmp_path / "results.csv"
    before = [dict(kind="file", path=str(original))]
    after = [dict(kind="file", path=str(target))]
    repair = dict(
        kind="validation_dossier_contract_repair",
        before=before,
        after=after,
        no_resubmission=True,
        science_arguments_unchanged=True,
        job_ids=["2"],
        evidence_call_id="verified",
    )
    node = dict(
        status="succeeded",
        jobs_confirmed_terminal=True,
        node_verification=True,
        job_ids=["2"],
        attempt_id="a",
        result=dict(work_dir=str(actual), job_id="2"),
        contract=dict(
            tool="run_cdft",
            expected_outputs=after,
            arguments=dict(
                action="submit", job_work_dir=str(base), output=str(original)
            ),
        ),
        output_contract_repair=repair,
        validation_dossier=dict(
            verdict="pass",
            attempt_id="a",
            method_facts=dict(
                cdft_native=dict(
                    work_dir=str(actual),
                    collected_csv_sha256=sha256(b"csv").hexdigest(),
                )
            ),
        ),
    )
    if change == "old_job":
        repair["job_ids"] = ["1"]
    if change == "mismatch":
        repair["after"] = before
    if change == "existing":
        original.write_bytes(b"original")
    path = tmp_path / "other.csv" if change == "different_file" else original
    source = dict(path=str(path))
    proof = bind_cdft_analysis_files(
        dict(tool="run_analysis_sandbox", depends_on=["compute"]),
        {"compute": node},
        dict(input_files=[source]),
    )
    assert bool(proof) == (change == "valid")
    assert source["path"] == str(target if change == "valid" else path)
