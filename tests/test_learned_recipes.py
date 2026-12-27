"""Real isolated sandbox -> reviewed publication -> private, request-only retrieval."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agents.config import AgentConfig
from agents.defns import ORCHESTRATOR
from agents.goal_contract import GoalContract
from agents.learned_recipes import RecipeLibrary
from agents.parallel_workflow import WorkflowStore
from agents.project_skills import session_discover
from agents.session import Session
from agents.state_io import json_transaction
from agents.watch_context import clear_context, set_context
from tests.test_sandbox_recipe import finished, factory

pytestmark = pytest.mark.parametrize("finished", ["corrected-clean"], indirect=True)


@pytest.fixture
def learned(tmp_path, finished):
    root, state = finished
    store = WorkflowStore(tmp_path / "data/state/parallel_workflows.json")
    learner = RecipeLibrary(store, root, "tester", "recipe", 1234, lambda: True)
    node = state["nodes"]["summarize"]
    path = node["result_ref"]["evidence_path"]
    script = node["result"]["correction_attempt_output_dir"] + "/script.py"
    sources = [(name, hashlib.sha256(Path(name).read_bytes()).hexdigest()) for name in (path, script)]
    delivery = dict(phase="published", review_status="verified", runtime_completed=True,
                    username="tester", conv_id="recipe", draft_id="a" * 64, publication_id="a" * 64,
                    workflow_status={"complete": True, "plan_version": state["plan_version"]},
                    workflow_status_read_guard={"workflow_id": store.identity("tester", "recipe")},
                    sources=sources, native_bindings=[{"step_id": "summarize", "token": node["token"]}])
    fresh = root.parent / "newsession"
    fresh.mkdir()
    session = Session(config=AgentConfig(project_root=tmp_path, model_provider="codex_cli"))
    session._runtime_snapshot = lambda: {}
    session._evidence_root = fresh / "evidence"
    session._recipe_library = RecipeLibrary(store, fresh, "tester", "newsession", 1234, lambda: True)
    set_context("tester", "newsession")
    try:
        yield learner, session, delivery, sources[-1][1]
    finally:
        clear_context()


def test_only_reviewed_delivery_can_teach_and_replay_is_idempotent(learned):
    learner, _, delivery, sha = learned
    for wrong in [dict(phase="limited"), dict(review_status="rejected_content"), dict(runtime_completed=False),
                  dict(username="bob"), dict(publication_id="stale"), dict(workflow_status_read_guard=None),
                  dict(sources=delivery["sources"][:1]), dict(workflow_status_read_guard={"workflow_id": "bad"}),
                  dict(workflow_status={"complete": True, "plan_version": 12}),
                  dict(sources=[]), dict(native_bindings=[{"step_id": "summarize", "token": "other"}])]:
        assert learner.remember({**delivery, **wrong}) == 0
    assert not learner.path.exists()
    assert learner.remember(delivery) == 1
    before = learner.path.stat().st_ino
    assert learner.remember(delivery) == 1 and learner.path.stat().st_ino == before
    raw = learner.path.read_text()
    assert sha in raw and "/inputs/" not in raw and str(learner.root) not in raw
    assert len(json.loads(raw)["rows"]) == 1


def test_no_dag_and_owner_isolation_with_stale_or_deleted_sources(learned):
    learner, actor, delivery, sha = learned
    lib = actor._recipe_library
    assert learner.remember(delivery) == 1
    assert not session_discover(actor, "sandbox", "csv")["learned_recipes"]
    summary, = session_discover(actor, "sandbox", "json")["learned_recipes"]
    assert summary["self_corrected"] and summary["script_sha256"] == sha
    assert "script_path" not in summary and "script" not in summary
    assert not lib.lookup(actor, {"username": "tester", "conv_id": "recipe"}, recipe_sha256=sha)[1]
    assert not lib.lookup(actor, {}, recipe_sha256="0" * 64)[1]
    assert not lib.lookup(actor, {}, "不要复用", recipe_sha256=sha)[1]
    for query in ("不允许从历史会话复用脚本", "don't use previous scripts"):
        actor.context["scientific_review_question"] = query
        assert not session_discover(actor, recipe_sha256=sha)["learned_recipes"]
    actor.context.clear()
    owner = lib.is_current
    lib.is_current = lambda: False
    assert not lib.lookup(actor, {}, recipe_sha256=sha)[1]
    lib.is_current = owner
    other = RecipeLibrary(lib.store, lib.root, "tester", "newsession", 5678, owner)
    assert other.path != lib.path and not other.lookup(actor, {}, recipe_sha256=sha)[1]
    set_context("other", "newsession")
    assert not lib.lookup(actor, {}, recipe_sha256=sha)[1]
    set_context("tester", "newsession")
    assert lib.lookup(actor, {}, recipe_sha256=sha)[1]
    source = learner.root / "input.csv"
    saved = source.read_bytes()
    source.write_text("input\n456\n")
    assert not lib.lookup(actor, {}, recipe_sha256=sha)[1]
    source.write_bytes(saved)
    with json_transaction(lib.store.path) as data:
        key = lib.store.identity("tester", "recipe")
        node = data["workflows"][key]["nodes"]["summarize"]
        old = node["token"]
        node["token"] = "superseded"
    assert not lib.lookup(actor, {}, recipe_sha256=sha)[1]
    with json_transaction(lib.store.path) as data:
        data["workflows"][key]["nodes"]["summarize"]["token"] = old
    assert lib.lookup(actor, {}, recipe_sha256=sha)[1]
    lib.store.retire(key)
    assert lib.lookup(actor, {}, recipe_sha256=sha) == ([], None)
    assert not session_discover(actor, "", "json")["learned_recipes"]


def test_only_transient_selected_tool_result_contains_code(learned, monkeypatch):
    learner, actor, delivery, sha = learned
    assert learner.remember(delivery)
    calls = []
    def provider(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(content=[], stop_reason="end_turn")
    monkeypatch.setattr("agents.codex_provider.call_codex_model", provider)
    request = "跨会话复用 JSON 转换"
    actor.goal_contract = GoalContract.from_user_message(request)
    actor.messages = [{"role": "user", "content": request}]
    actor._call_api(ORCHESTRATOR)
    assert sha in json.dumps(calls[-1]["messages"])
    assert "/inputs/T1.csv" not in json.dumps(calls[-1]["messages"])
    params = {"recipe_sha256": sha}
    result = session_discover(actor, **params)
    assert result["inspect_recipe"] == sha
    actor.memory.record_tool_call(ORCHESTRATOR.name, "discover_skills", params, json.dumps(result))
    from agents.state_io import compact_checkpoint_evidence
    compact_checkpoint_evidence(actor.export_state(), actor._evidence_root)
    result["evidence_ref"] = {"call_id": actor.memory.tool_call_log[-1]["call_id"], "tool": "discover_skills"}
    actor.messages.extend([
        {"role": "assistant", "content": [{"type": "tool_use", "name": "discover_skills", "id": "read", "input": params}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "read", "content": json.dumps(result)}]},
    ])
    actor._call_api(ORCHESTRATOR)
    assert "/inputs/T1.csv" in json.dumps(calls[-1]["messages"])
    assert "/inputs/T1.csv" not in json.dumps(calls[-1]["system"])
    assert "/inputs/T1.csv" not in json.dumps(actor.export_state(), default=str)
    assert actor.context["model_call_metrics"][-1]["history_compaction"]["recipe_inspected"] == sha
    from agents.learned_recipes import inspection_receipts
    call = actor.memory.tool_call_log[-1]
    node = dict(origin_goal_version=actor.goal_contract.version, started_at=call["time"] + 5,
                status="succeeded", result={"script_sha256":"2" * 64})
    record, = inspection_receipts(actor, node)
    assert record["reference_script_sha256"] == sha and record["executed_script_sha256"] == "2" * 64
    assert not inspection_receipts(actor, dict(node, started_at=call["time"] - 1))
    assert not inspection_receipts(actor, dict(node, origin_goal_version=999))
    actor.messages[-1]["content"].append({"type": "text", "text": "new request"})
    actor._call_api(ORCHESTRATOR)
    assert "/inputs/T1.csv" not in json.dumps(calls[-1]["messages"])
    actor.messages[-1]["content"].pop()
    actor.messages[-2]["content"][0]["name"] = "read_file"
    actor._call_api(ORCHESTRATOR)
    assert "/inputs/T1.csv" not in json.dumps(calls[-1]["messages"])
    Path(record["path"]).write_text("{}")
    assert not inspection_receipts(actor, node)
    actor.messages.extend([{"role": "assistant", "content": "ok"}, {"role": "user", "content": "thanks"}])
    actor._call_api(ORCHESTRATOR)
    assert "/inputs/T1.csv" not in json.dumps(calls[-1]["messages"])


def test_broken_index_rows_cannot_inject_guidance_or_hide_a_valid_method(learned):
    learner, actor, delivery, sha = learned
    assert learner.remember(delivery)
    with json_transaction(learner.path) as data:
        valid = data["rows"][0]
        broken = dict(valid, summary={**valid["summary"], "guide": "INJECTED"})
        stale = [dict(valid, conv="removed" + str(i)) for i in range(9)]
        data["rows"] = [broken, *stale, valid]
    result = session_discover(actor, "", "json")
    assert "INJECTED" not in json.dumps(result)
    assert result["learned_recipes"][0]["script_sha256"] == sha
    assert actor._recipe_library.lookup(actor, {}, recipe_sha256=sha)[1]
    learner.path.write_text("broken")
    result = session_discover(actor, "sandbox", "json")
    assert result["ok"] and not result["learned_recipes"]


def test_excluded_outputs_never_trigger_historical_hints(learned):
    from agents.learned_recipes import _requested_formats
    learner, actor, delivery, sha = learned
    assert learner.remember(delivery)
    for query in ("只要CSV，不要导出 JSON", "export csv without generating any JSON",
                  "CSV, not JSON", "只要 CSV，不输出为JSON"):
        assert _requested_formats(query) == ({"csv"}, {"json"})
        assert not actor._recipe_library.lookup(actor, {}, "复用方法 " + query, automatic=True)[0]
    assert _requested_formats("生成 JSON 文件，不要导出 CSV。") == ({"json"}, {"csv"})
    assert _requested_formats("CSV and JSON") == ({"csv", "json"}, set())
    assert not actor._recipe_library.lookup(actor, {}, "复用方法，不要 JSON", automatic=True)[0]
    assert actor._recipe_library.lookup(actor, {}, "只读，复用 JSON，不要 CSV", automatic=True)[0]


def test_simultaneous_script_inspections_keep_two_bound_receipts(learned, monkeypatch):
    from agents.learned_recipes import inspection_receipts, project_recipes
    from agents.state_io import compact_checkpoint_evidence
    learner, actor, delivery, sha = learned
    assert learner.remember(delivery)
    role = ORCHESTRATOR.name
    actor.goal_contract = GoalContract.from_user_message("比较两个历史脚本")
    inputs, results = [], []
    expected = [sha, "b" * 64, "c" * 64]
    for index, key in enumerate([sha, sha, *expected[1:]]):
        args = {"recipe_sha256": key}
        reply = {"inspect_recipe": key}
        actor.memory.record_tool_call(role, "discover_skills", args, json.dumps(reply))
        reply["evidence_ref"] = {"call_id": actor.memory.tool_call_log[-1]["call_id"], "tool": "discover_skills"}
        inputs.append(dict(type="tool_use", id=str(index), name="discover_skills", input=args))
        results.append(dict(type="tool_result", tool_use_id=str(index), content=json.dumps(reply)))
    compact_checkpoint_evidence(actor.export_state(), actor._evidence_root)
    requests = []
    def lookup(*args, recipe_sha256):
        requests.append(recipe_sha256)
        return [], "print(" + repr(recipe_sha256) + ")"
    monkeypatch.setattr(actor._recipe_library, "lookup", lookup)
    metrics = {}
    project_recipes(actor, role, {}, [dict(role="assistant", content=inputs), dict(role="user", content=results)], metrics)
    assert requests == expected[:2]
    assert [v["script_sha256"] for v in metrics["recipe_reads"]] == expected[:2]
    assert ["untrusted_reference_code" in json.loads(r["content"]) for r in results] == [True, False, True, False]
    actor.context["model_call_metrics"] = [dict(agent=role, succeeded=True, history_compaction=metrics)]
    node = dict(status="succeeded", started_at=actor.memory.tool_call_log[-1]["time"] + 1,
                origin_goal_version=actor.goal_contract.version, result={"script_sha256": "9" * 64})
    assert [r["reference_script_sha256"] for r in inspection_receipts(actor, node)] == expected[:2]
    metrics.pop("recipe_reads")
    assert [r["reference_script_sha256"] for r in inspection_receipts(actor, node)] == [sha]
