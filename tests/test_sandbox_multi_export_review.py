"""Replay real offline commands and inspect opaque databases only in the OS sandbox."""

import hashlib
import json
from pathlib import Path

import pytest

from agents.sandbox_cli_review import _differing_columns, verify_export
from agents.sandbox_table_review import sqlite_observation
from tests.test_data_sandbox import owned, run


def record(path):
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


@pytest.mark.parametrize("change", ["none", "log", "sha", "csv"])
def test_explicit_repeated_input_flags_and_unmodified_output(tmp_path, monkeypatch, change):
    monkeypatch.setenv("BIMEM_SANDBOX_ALLOW_LOCAL", "1")
    root, source = owned(tmp_path)
    module = root / "analyze.py"
    module.write_text(
        """
import argparse
from pathlib import Path
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--results', required=True)
    parser.add_argument('--log', nargs=2, action='append', required=True)
    parser.add_argument('--output', required=True)
    args=parser.parse_args()
    assert [k for k,v in args.log]==['A','B']
    assert all(Path(v).read_text()==k for k,v in args.log)
    Path(args.output).write_bytes(Path(args.results).read_bytes())
"""
    )
    sources = [record(source)]
    for name in "AB":
        p = root / name / "solver.log"
        p.parent.mkdir()
        p.write_text(name)
        sources.append(record(p))
    out = root / "answer.csv"
    out.write_bytes(source.read_bytes())
    result = dict(
        input_sources=sources,
        artifact_observations=[record(module), record(out)],
        evidence_scope="sandbox_derived_artifacts",
    )
    if change == "log":
        p.write_text("C")
    if change == "sha":
        sources[1]["sha256"] = "0" * 64
    if change == "csv":
        out.write_text("edited")
    node = dict(
        status="succeeded",
        contract=dict(tool="run_analysis_sandbox", arguments={"network_access": False}),
    )
    replay = verify_export(root, result, node, "reusable Python")
    if change == "none":
        assert replay["identical_csv"] and replay["exit_code"] == 0
        assert len(replay["ordered_input_hashes"]) == 3
        assert replay["scientific_acceptance"] is False
    else:
        assert replay is None


def test_differences_are_retained_without_exposing_data():
    assert _differing_columns(b"a,b\n1,secret", b"a,b\n1,different") == [1]
    assert _differing_columns(b"a,b\n1,2", b"a,b\n1,3\n2,4") is None


@pytest.mark.parametrize("case", ["normal", "changed", "view", "sensitive"])
def test_sqlite_inspection_has_bounded_values_and_no_sql_from_host(tmp_path, monkeypatch, case):
    monkeypatch.setenv("BIMEM_SANDBOX_ALLOW_LOCAL", "1")
    root, source = owned(tmp_path)
    ddl = "CREATE TABLE material(name TEXT, value REAL)"
    if case == "view":
        ddl = "CREATE VIEW material AS SELECT 1"
    if case == "sensitive":
        ddl = "CREATE TABLE material(api_key TEXT, value REAL)"
    code = (
        "import sqlite3\ndb=sqlite3.connect('/output/material.sqlite')\ndb.execute(" + repr(ddl) + ")\n"
    )
    if case != "view":
        code += "db.execute(\"INSERT INTO material VALUES ('A',2.5)\")\ndb.commit()\n"
    code += "db.close()"
    result = run(root, source, code, [dict(name="material.sqlite", format="file")])
    assert result["ok"]
    output = record(root / "attempt/artifacts/material.sqlite")
    if case == "changed":
        output["sha256"] = "0" * 64
    obs = sqlite_observation(root, dict(input_sources=[record(source)], artifact_observations=[output]))
    if case == "normal":
        assert obs["untrusted_tables"][0]["rows"] == [["A", 2.5]]
        assert obs["trusted_instructions"] is False and obs["integrity_check"] == "ok"
        assert obs["database_sha256"] == output["sha256"]
        receipt = json.loads(Path(obs["receipt"]["path"]).read_text())
        assert receipt["sandbox"]["os_isolated"] and not receipt["sandbox"]["network"]
    else:
        assert obs is None
