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
    if getattr(request, "param", None) == "correct":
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
    assert json.loads(source["artifact_observations"][0]["untrusted_data"]) == {"secret": 123}
    refs = source_references({"payload": {"native_result_sources": sources}})
    assert len(refs) == 4 and sources_unchanged(refs)
    assert source["script_source"]["path"] in {name for name, _ in refs}
    path.write_text('{"secret": 124}')
    assert not sources_unchanged(refs)
    assert not native_result_sources(state, root / "evidence", str(path))
