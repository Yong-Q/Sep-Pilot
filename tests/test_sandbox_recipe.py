"""Use the native DAG and real OS sandbox, with no external model calls."""
import hashlib
import json
from pathlib import Path

import pytest

from tests.test_parallel_workflow import eventually, factory, node


@pytest.fixture
def finished(factory, tmp_path, monkeypatch, request):
    from agents import registry, workspace
    root = tmp_path / "runs/tester/recipe"
    source = root / "input.csv"
    output = root / "summary"
    artifact = output / "artifacts/summary.json"
    args = dict(script="open('/output/summary.json','w').write('{\\\"secret\\\":123}')",
                input_files=[dict(input_id="T1", format="csv", path=str(source))],
                output_dir=str(output), network_access=False,
                declared_outputs=[dict(name="summary.json", format="json")])
    mode = getattr(request, "param", None)
    if mode in {"clean", "corrected-clean"}:
        args["script"] = (
            "import json\n"
            "value = int(open('/inputs/T1.csv').read().splitlines()[1])\n"
            "open('/output/summary.json', 'w').write(json.dumps({'value': value}))"
        )
    if mode in {"correct", "corrected-clean"}:
        from types import SimpleNamespace
        from agents.report_authoring_session import ReportStageSession

        original = args["script"]
        args["script"] = "raise ValueError('needs correction')"

        def correction(actor, role):
            block = SimpleNamespace(type="tool_use", id="test", name="return_report_stage_data",
                                    input={"correction": {"script": original}})
            return SimpleNamespace(id="fixture", content=[block])

        monkeypatch.setattr(ReportStageSession, "_call_api", correction)
    contract = node("summarize", tool="run_analysis_sandbox", args=args, outputs=[str(artifact)])
    runtime = factory([contract], cid="recipe")
    monkeypatch.setattr(registry, "get_config", lambda: runtime.main.config)
    monkeypatch.setattr(workspace, "get_config", lambda: runtime.main.config)
    source.write_text("input\n123\n")
    runtime.start(1)
    runtime.tick()
    eventually(lambda: runtime.snapshot()["nodes"]["summarize"]["status"] in {"succeeded", "failed"}, timeout=30)
    state = runtime.snapshot()
    assert state["nodes"]["summarize"]["status"] == "succeeded"
    return root, state


def test_native_script_reference(finished):
    from agents.sandbox_recipe import sandbox_recipe_candidate
    root, state = finished
    candidate = sandbox_recipe_candidate(root, state, "json")
    assert candidate
    path = root / candidate["script_path"]
    assert path.name == "script.py"
    assert candidate["script_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert "secret" not in json.dumps(candidate)
    assert not candidate["execution_authority"] and not candidate["scientific_acceptance"]
    assert sandbox_recipe_candidate(root, state, "csv") is None


def test_rejects_foreign_or_stale_runtime_and_approval(finished):
    from copy import deepcopy
    from agents.sandbox_recipe import sandbox_recipe_candidate

    root, state = finished
    for field in ("username", "conv_id", "plan_version"):
        assert sandbox_recipe_candidate(root, dict(state, **{field: "foreign"}), "json") is None
    for field, value in (("status", "failed"), ("token", "stale"), ("phase", "prefinish"),
                         ("result", {"ok": True}), ("tool_returned", False)):
        stale = deepcopy(state)
        stale["nodes"]["summarize"][field] = value
        assert sandbox_recipe_candidate(root, stale, "json") is None
    state["goal_contract"]["approved_nodes"][0]["arguments"]["script"] = "pass"
    assert sandbox_recipe_candidate(root, state, "json") is None


def test_rechecks_script_receipts_original_bytes_and_outputs(finished):
    from agents.sandbox_recipe import sandbox_recipe_candidate

    root, state = finished
    node_data = state["nodes"]["summarize"]
    ref = node_data["result_ref"]
    script = root / sandbox_recipe_candidate(root, state, "json")["script_path"]
    for path in [root / "input.csv", root / "summary/artifacts/summary.json", script,
                 root / "summary/execution.json", Path(ref["evidence_path"]), Path(ref["checkpoint_path"])]:
        original = path.read_bytes()
        path.write_bytes(b"x" * len(original))
        assert sandbox_recipe_candidate(root, state, "json") is None
        path.write_bytes(original)
    assert sandbox_recipe_candidate(root, state, "json")
    other = root.parent / "foreign.py"
    script.rename(other)
    script.symlink_to(other)
    assert sandbox_recipe_candidate(root, state, "json") is None
    script.unlink()
    script.hardlink_to(other)
    assert sandbox_recipe_candidate(root, state, "json") is None


@pytest.mark.parametrize("state", [None, {}, {"nodes": None}, {"plan_version": 1}])
def test_malformed_snapshot_is_not_a_candidate(tmp_path, state):
    from agents.sandbox_recipe import sandbox_recipe_candidate
    assert sandbox_recipe_candidate(tmp_path, state, "json") is None


@pytest.mark.parametrize("finished", ["correct"], indirect=True)
def test_final_attempt_selected_after_native_self_correction(finished):
    from agents.sandbox_recipe import sandbox_recipe_candidate

    root, state = finished
    candidate = sandbox_recipe_candidate(root, state, "json")
    attempts = state["nodes"]["summarize"]["result"]["correction_attempts"]
    assert len(attempts) == 2
    assert candidate["script_sha256"] == attempts[-1]["script_sha256"]
    assert candidate["script_sha256"] != attempts[0]["script_sha256"]
    assert root / candidate["script_path"] == Path(attempts[-1]["output_dir"]) / "script.py"


def test_completed_sandbox_link_is_reviewable_but_never_scientific_acceptance(finished):
    from agents.scientific_review import native_result_sources
    from agents.answer_delivery import source_references, sources_unchanged
    root, state = finished
    path = root / "summary/artifacts/summary.json"
    sources = native_result_sources(state, root / "evidence", str(path))
    assert len(sources) == 1
    source, = sources
    assert source["evidence_scope"] == "sandbox_derived_artifacts"
    assert source["scientific_acceptance"] is False and source["method_facts"] == {}
    assert source["input_sources"][0]["untrusted_csv_data"] == dict(
        columns=["input"], rows=[["123"]], complete=True, trusted_instructions=False)
    assert json.loads(source["artifact_observations"][0]["untrusted_data"]) == {"secret": 123}
    refs = source_references({"payload": {"native_result_sources": sources}})
    assert len(refs) == 4 and sources_unchanged(refs)
    assert source["script_source"]["path"] in {name for name, _ in refs}
    path.write_text('{"secret": 124}')
    assert not sources_unchanged(refs)
    assert not native_result_sources(state, root / "evidence", str(path))


@pytest.mark.parametrize("finished, corrected", [("clean", False), ("corrected-clean", True)], indirect=["finished"])
def test_reference_returns_exact_final_script_with_verified_call_digest(finished, corrected):
    from agents.sandbox_recipe import sandbox_recipe_reference

    root, state = finished
    node_data = state["nodes"]["summarize"]
    script = Path(node_data["result"]["correction_attempt_output_dir"]) / "script.py"
    call = Path(node_data["result_ref"]["evidence_path"])
    assert sandbox_recipe_reference(root, state, "summarize") == {
        "script": script.read_text(),
        "script_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
        "source_sha256": hashlib.sha256(call.read_bytes()).hexdigest(),
        "input_formats": ["csv"], "output_formats": ["json"], "self_corrected": corrected,
    }
    assert sandbox_recipe_reference(root, state, "other") is None
    assert sandbox_recipe_reference(root, state, None) is None
    assert sandbox_recipe_reference(root, dict(state, username="other"), "summarize") is None
    script.write_text("pass")
    assert sandbox_recipe_reference(root, state, "summarize") is None


def test_reference_rejects_sensitive_script_even_when_other_receipts_are_valid(finished):
    from agents.sandbox_recipe import sandbox_recipe_reference
    root, state = finished
    assert sandbox_recipe_reference(root, state, "summarize") is None


@pytest.mark.parametrize("script", [
    "api_key='example'", "# token=example", "p='/home/user/out'",
    "p='/tmp/../etc/passwd'", "p='runs/user/history'", r"p='\x2fhome/user'",
    r"p=r'C:\private\results'", "import requests", "from urllib import request",
    "u='https://invalid.test'", "p='oldconversation'", "x='sk-1234567890'",
    "#" + "数" * 4096,
], ids=["key", "token", "host", "escape", "runs", "encoded", "drive", "network", "import",
        "url", "conversation", "credential", "byte-limit"])
def test_reference_filters_private_or_nonportable_source(script):
    from agents.sandbox_recipe import _portable_script
    assert not _portable_script(script, Path("/project/runs/user/oldconversation"))


def test_reference_allows_sandbox_paths_and_exact_byte_limit():
    from agents.sandbox_recipe import _portable_script
    clean = "paths=['/inputs/T1.csv','/tmp/work','/output/table.csv']\n#"
    assert _portable_script(clean.ljust(12 * 1024), Path("/project/runs/user/oldconversation"))


@pytest.mark.parametrize("network", ["requested", "final", "earlier"])
def test_reference_declines_network_enabled_attempts_before_script_read(network):
    from agents.sandbox_recipe import _reference
    args = {"network_access": network == "requested"}
    result = {"sandbox": {"network": network == "final"}, "correction_attempts": [
        {"sandbox_network_enabled": network == "earlier"}, {"sandbox_network_enabled": False}]}
    assert _reference(None, result, args, None, None) is None


@pytest.mark.parametrize('raw', [
    b'name,value\nA,=HYPERLINK(1)\n', b'k,password\nx,secret\n',
    b'k,v\na,/home/somewhere\n', b'k,k\na,b\n', b'x,y\n1\n',
    b'x\n' + b'1\n'*33, b'x\n' + b'a'*8200, b'x\n\xff\n', b'x\n\x00\n',
])
def test_csv_preview_omits_unsafe_or_oversize_content(raw):
    from agents.sandbox_recipe import _csv_review_table
    assert _csv_review_table(raw) is None


def test_csv_preview_preserves_quotes_and_original_row_order():
    from agents.sandbox_recipe import _csv_review_table
    table = _csv_review_table(b'material,error_kind\nB,"95% CI, five blocks"\nA,NA\n')
    assert table['rows'] == [['B', '95% CI, five blocks'], ['A', 'NA']]
    assert table['trusted_instructions'] is False


def test_provenance_paths_do_not_hide_verified_measurement_rows():
    from agents.sandbox_recipe import _csv_review_table
    data = (b'material,CH4_data_path,loading\n'
            b'B,/home/other/run/b.data,4.3\nA,/home/other/run/a.data,8.1\n')
    result = _csv_review_table(data)
    assert result['columns'] == ['material','loading']
    assert result['rows'] == [['B','4.3'],['A','8.1']]
    assert not result['complete'] and result['omitted_column_count'] == 1
    assert '/home' not in str(result)
    assert _csv_review_table(data.replace(b'8.1',b'/home/private')) is None
    assert _csv_review_table(data.replace(b'8.1',b'=HYPERLINK(1)')) is None
