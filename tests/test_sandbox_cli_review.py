import hashlib
from pathlib import Path
import pytest
from agents.sandbox_cli_review import verify_export


@pytest.mark.parametrize(
    "case",
    [
        "match",
        "changed_output",
        "changed_script",
        "network",
        "no_request",
        "changed_input",
    ],
)
def test_cli_evidence_is_exact_offline_and_only_when_requested(
    tmp_path, monkeypatch, case
):
    root = tmp_path / "u" / "c"
    root.mkdir(parents=True)
    monkeypatch.setenv("BIMEM_SANDBOX_ALLOW_LOCAL", "1")

    def write(name, data):
        path = root / name
        path.write_bytes(data)
        return dict(path=str(path), sha256=hashlib.sha256(data).hexdigest())

    inp = write("input.csv", b"x,y\n1,2\n")
    expected = write(
        "answer.csv", b"x,y\n1,3\n" if case == "changed_output" else b"x,y\n1,2\n"
    )
    script = write(
        "analysis.py",
        b"""import argparse
from pathlib import Path
if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('a')
    parser.add_argument('b')
    args=parser.parse_args()
    Path(args.b).write_bytes(Path(args.a).read_bytes())
""",
    )
    node = dict(
        status="succeeded",
        contract=dict(
            tool="run_analysis_sandbox",
            arguments=dict(network_access=case == "network"),
        ),
    )
    source = dict(
        evidence_scope="sandbox_derived_artifacts",
        input_sources=[inp],
        artifact_observations=[script, expected],
    )
    if case == "changed_script":
        script["sha256"] = "0" * 64
    if case == "changed_input":
        inp["sha256"] = "0" * 64
    result = verify_export(
        root, source, node, "summary" if case == "no_request" else "reusable Python CLI"
    )
    if case in {"match", "changed_output"}:
        assert result["identical_csv"] == (case == "match")
        assert (
            result["scientific_acceptance"] is False
            and result["script_sha256"] == script["sha256"]
        )
        assert Path(result["receipt"]["path"]).is_file()
    else:
        assert result is None
