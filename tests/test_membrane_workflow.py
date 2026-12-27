"""Regression tests for the coordinator, dispatch, review and model handoff."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agents.config import AgentConfig
from agents.defns import ANALYST, ORCHESTRATOR
from agents.goal_contract import GoalContract
from agents.lifecycle import native_progress_receipt, superseded_runtime_event
from agents.membrane import ADAPTERS, DESIGN, RESULT, SURROGATE, UNIMOF, _inputs
from agents.membrane_results import verify
from agents.parallel_workflow import conflicts, resources_for
from agents.recovery import is_submission
from agents.registry import get_registry
from agents.session import Session
from agents.task_line import TaskLineStore
from agents.workflow_compiler import compile_workflow_changes
from agents.workflow_result_inspection import native_inspection_kind


def test_scientific_plan_runs_downstream_models_in_parallel(tmp_path):
    root = tmp_path / "runs/u/c"
    nodes = [
        dict(step_id="fw", agent="analyst", tool=DESIGN, depends_on=[],
             arguments=dict(edit="remove_F", list_seeds=True, frank_wolfe=True)),
        dict(step_id="edit", agent="analyst", tool=DESIGN, depends_on=["fw"],
             input_bindings={"input_path": dict(step_id="fw", output_index=0)},
             arguments=dict(edit="remove_F", seed_count=2, top_k=1)),
    ]
    for tool in (SURROGATE, UNIMOF):
        nodes.append(dict(step_id=tool, agent="analyst", tool=tool, depends_on=["edit"],
                          input_bindings={"input_path": dict(step_id="edit", output_index=0)}, arguments={}))
    changes = [dict(operation="upsert", step_id=n["step_id"], node=n) for n in nodes]
    compiled = compile_workflow_changes(changes, get_registry(), tmp_path, root)
    fw, edit, graph, unimof = [item["node"] for item in compiled.changes]
    assert edit["arguments"]["input_path"] == fw["expected_outputs"][0]
    for node in (graph, unimof):
        assert node["arguments"]["input_path"] == edit["expected_outputs"][0]
        assert Path(node["arguments"]["output_dir"]).is_relative_to(root)
    left, right = (resources_for(node, tmp_path, root) for node in (graph, unimof))
    assert not any(conflicts(a, b) for a in left for b in right)
    for name in ADAPTERS:
        assert name in ANALYST.function_map()
        assert is_submission(name, {})
        assert native_inspection_kind({"tool": name}) == "membrane_native"


def test_fixed_checkpoint_scope_and_execution_authority(tmp_path, monkeypatch):
    from agents import task_line
    store = TaskLineStore(str(tmp_path / "lines.json"))
    store.begin_line("case", username="u", conv_id="case")
    monkeypatch.setattr(task_line, "get_store", lambda: store)
    session = Session(config=AgentConfig(project_root=tmp_path))
    session._current_line_id = "case"
    session.current_agent = ORCHESTRATOR
    session.goal_contract = GoalContract.from_user_message("直接执行 Uni-MOF 乙烯乙烷吸附预测，298 K")
    node = dict(step_id="score", description="predict", agent="analyst", tool=UNIMOF,
                arguments=dict(input_path=str(tmp_path / "sample.cif")), depends_on=[])
    draft = session._record_workflow_draft([node], "Return the predicted uptake and model scope")
    with pytest.raises(ValueError, match="current complete"):
        session._propose_workflow_patch(0, "Use real model", draft_version=42)
    receipt = session._propose_workflow_patch(0, "Use real model", draft_version=draft["version"])
    assert receipt["status"] == "approved"
    for prompt in ("直接执行 CO2/N2 预测", "直接执行乙烯乙烷吸附预测 350 K"):
        assert not GoalContract.from_user_message(prompt).guard_tool_call(UNIMOF, node["arguments"])[0]


def test_model_configuration_is_not_a_tool_argument():
    for tool in ADAPTERS:
        assert get_registry().validate_params(tool, dict(output_dir="new", python="/unknown", checkpoint="x"))
    assert get_registry().validate_params(DESIGN, dict(output_dir="new", edit="remove_F"))
    assert get_registry().validate_params(SURROGATE, dict(output_dir="a", input_path="x.cif", min_retention=0.8))


def test_completion_requires_matching_attempt_and_keeps_final_delivery():
    job = dict(username="u", conv_id="c", job_id="42", tool=DESIGN, attempt_id="a", recovery_key="r",
               state="COMPLETED", terminal=True, failed=False)
    node = dict(contract={"tool": DESIGN}, status="prefinish", jobs_confirmed_terminal=True, job_ids=["42"],
                attempt_id="a", recovery_key="r", validation_dossier={"evidence_call_id": "e"})
    state = dict(username="u", conv_id="c", plan_version=2, goal_contract={"approved_plan_version": 2},
                 status="active", nodes={"design": node})
    event = dict(event_id="event", kind="job_completed", supervisor="pending", payload={"job": job})
    assert native_progress_receipt(event, state)["not_resubmitted"]
    for changed in ({"state": "FAILED"}, {"attempt_id": "old"}, {"username": "other"}, {"job_id": "43"}):
        assert not native_progress_receipt(dict(event, payload={"job": {**job, **changed}}), state)
    assert not native_progress_receipt(dict(event, kind="worker_completed"), state)
    proposal = dict(kind="plan_patch_proposed", payload={"patch": {"new_version": 2}})
    assert superseded_runtime_event(proposal, state)
    assert not superseded_runtime_event(proposal, dict(state, plan_version=1))


def test_valid_empty_screen_and_changed_receipt(tmp_path, monkeypatch):
    root = tmp_path / "runs/u/c"
    work = root / "design"
    work.mkdir(parents=True)
    spec = dict(owner=dict(username="u", conv_id="c"), attempt_id="a", tool=DESIGN, adapter="inverse",
                parent=None, inputs=[], request={})
    raw = json.dumps(spec).encode()
    sha = hashlib.sha256(raw).hexdigest()
    (work / "membrane_request.json").write_bytes(raw)
    (work / "job.done").write_text("123")
    path = work / RESULT
    payload = dict(spec, schema_version=1, physical_validation=False, request_sha256=sha, job_id="123",
                   result=dict(mode="archive_screen", candidates=[], qualified=0, scanned=9))
    path.write_text(json.dumps(payload))
    node = dict(attempt_id="a", contract=dict(tool=DESIGN, arguments=dict(output_dir=str(work))),
                result=dict(work_dir=str(work), request_sha256=sha, job_id="123"), job_ids=["123"])
    assert verify(root, node)["count"] == 0
    job = dict(username="u", conv_id="c", tool=DESIGN, job_id="123", work_dir=str(work), attempt_id="a",
               state="COMPLETED", terminal=True, failed=False)
    monkeypatch.setattr("agents.job_watch.get_watch", lambda: {"123": job})
    from agents.parallel_workflow import WorkflowStore
    source = dict(path=str(path), size=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    node.update(status="succeeded", node_verification={"owner": "analyst"},
                validation_dossier={"method_facts": {"membrane_native": {"sources": [source]}}})
    monkeypatch.setattr(WorkflowStore, "snapshot", lambda self, key: {"nodes": {"design": node}})
    args = dict(input_path=str(path))
    config = SimpleNamespace(project_root=tmp_path)
    assert _inputs(UNIMOF, args, root, config)[1] == []
    path.write_text(json.dumps(payload, indent=2))
    with pytest.raises(ValueError, match="changed after acceptance"):
        _inputs(UNIMOF, args, root, config)
    job["attempt_id"] = "b"
    with pytest.raises(ValueError, match="owned"):
        _inputs(UNIMOF, args, root, config)
    (work / "job.done").write_text("124")
    with pytest.raises(ValueError, match="another job"):
        verify(root, node)


def test_completed_job_survives_a_concurrent_read_during_taskline_sync(tmp_path, monkeypatch):
    from agents import job_watch, slurm, task_line
    watch = job_watch.JobWatch(str(tmp_path / "jobs.json"))
    watch.register("42", username="u", conv_id="c", tool=UNIMOF)
    monkeypatch.setattr(slurm, "batch_fetch_states", lambda ids: {
        "42": dict(status="COMPLETED", terminal=True, failed=False)})
    snapshots = []

    def sync(*args, **kwargs):
        snapshots.append(watch.get("42"))

    monkeypatch.setattr(task_line, "get_store", lambda: SimpleNamespace(mark_job_done=sync))
    watch._poll_once()
    assert snapshots[0]["terminal"] and snapshots[0]["state"] == "COMPLETED"
    notices = watch.drain_notifications()
    assert len(notices) == 1
    watch.ack_notification("42", notices[0]["notification_id"])
    watch._poll_once()
    assert watch.drain_notifications() == []
    assert watch.get("42")["terminal"]


def test_same_batch_retention_uses_rescored_seed_and_effective_threshold():
    from tools.membrane_inverse import screen_fresh
    seed = dict(name="parent", cif_sha256="parent_hash", status="scored",
                adsorption_ratio=1.9, diffusion_ratio=2.1, q4=2, D4_m2_s=1e-8)
    edit = dict(name="child", root="parent", cif_sha256="child_hash")
    design = dict(mode="linker_edit", candidates=[edit], seed_references=[seed],
                  seed_metrics={}, common_gate=dict(q4_min_molL=0.1, D4_log10_min_m2_s=-10))
    row = dict(cif_sha256="child_hash", q4=1.8, q6=1, predicted_logD=[-8, -9], status="scored")
    result = screen_fresh(design, [row], {}, seed_rows=[seed])
    assert result["reference_basis"] == "same_batch"
    assert row["q4_retention"] == pytest.approx(0.9)
    assert row["min_effective_adsorption_ratio"] == 1.9
    assert result["rejected"][0]["reasons"] == ["adsorption_ratio"]
    with pytest.raises(ValueError, match="original structures"):
        screen_fresh(design, [row], {}, seed_rows=[dict(seed, cif_sha256="other")])


def test_owner_review_still_requires_a_fresh_inspection():
    from agents.scientific_owner_runner import _bound_inspections
    binding = dict(producer_call_id="submitted", dossier_call_id="dossier")
    def bound(*ids):
        return _bound_inspections(list(ids), {"fresh"}, binding)
    assert bound("dossier", "fresh", "submitted") == ["fresh"]
    assert bound("fresh", "previous") == []
    assert bound("submitted", "dossier") == []


def test_new_proposal_allows_only_current_failure_diagnosis():
    from agents.failure_recovery import _same_approved_goal_with_continuations
    from agents.workflow_priority import order_events
    goal = dict(approved_plan_version=2, pending_plan_version=2, version=3, gases=["C2H4", "C2H6"])
    pending = dict(goal, pending_plan_version=3)
    assert _same_approved_goal_with_continuations(goal, pending)
    assert not _same_approved_goal_with_continuations(goal, dict(pending, gases=["CO2"]))
    assert not _same_approved_goal_with_continuations(goal, dict(pending, approved_plan_version=3))
    node = dict(status="failed", contract={"tool": DESIGN, "depends_on": []})
    recovery = dict(kind="worker_failure_recovery", time=3,
                    payload={"step_id": "s", "failure_recovery": {"stage": "diagnosis"}})
    uncertain = dict(kind="worker_uncertain", time=4)
    notice = dict(kind="job_failed", time=2)
    assert order_events([notice, recovery, uncertain], {"nodes": {"s": node}}) == [uncertain, recovery, notice]


def test_cli_report_actor_gets_only_the_bound_return_schema(tmp_path, monkeypatch):
    from agents.report_authoring_session import ReportStageSession
    session = ReportStageSession(config=AgentConfig(project_root=tmp_path, model_provider="codex_cli"))
    session._report_stage_request = dict(system="Review supplied data", messages=[{"role":"user","content":"data"}])
    session._report_stage_return_schema = dict(type="object", properties={"draft": {"type":"object"}})
    monkeypatch.setattr(Session, "_send_model_request", lambda self, role, kwargs, *args: kwargs)
    request = session._send_model_request(ANALYST, dict(model="test", system="unrelated", messages=[]), 0, {})
    assert request["messages"] == session._report_stage_request["messages"]
    assert request["system"] == session._report_stage_request["system"]
    assert [t["name"] for t in request["tools"]] == ["return_report_stage_data"]
    assert request["tools"][0]["input_schema"] == session._report_stage_return_schema


def test_catalog_exact_match_and_no_silent_substitution(tmp_path, monkeypatch):
    from agents import membrane
    folder = tmp_path / "shard"
    folder.mkdir()
    raw = json.dumps({"rows": [{"name": "abc+L43_CF3"}, {"name": "def+L31"}]}).encode()
    catalog = folder / "campaign.json"
    catalog.write_bytes(raw)
    (tmp_path / "prepared.json").write_text(json.dumps(
        {"config_sha256": {"shard": hashlib.sha256(raw).hexdigest()}}))
    monkeypatch.setattr(membrane, "installation", lambda *args: {"archive_dir": str(tmp_path)})
    assert membrane.lookup_seed({"seed": "def+L31"})["exact_match"]
    miss = membrane.lookup_seed({"seed": "abc+L43_CF3_typo"})
    assert not miss["exact_match"] and not miss["substitution_authorized"]
    assert miss["alternatives"] == ["abc+L43_CF3"]
    catalog.write_bytes(raw + b" ")
    with pytest.raises(ValueError, match="differs"):
        membrane.lookup_seed({"seed": "def+L31"})


def test_paired_results_use_one_native_report(tmp_path):
    from agents.workflow_compiler import expand_parallel_report_nodes
    changes = [{"operation": "upsert", "step_id": tool, "node": {"tool": tool}}
               for tool in (UNIMOF, SURROGATE, "generate_result_figures")]
    sources = [item["step_id"] for item in changes]
    changes.append({"operation": "upsert", "step_id": "report", "node": {
        "tool": "generate_scientific_report", "depends_on": sources,
        "arguments": {"source_steps": sources, "output_path": "report.md"}}})
    assert expand_parallel_report_nodes(changes, tmp_path) == changes


@pytest.mark.parametrize("pressure, allowed", [
    ("1 bar", True), ("0.1 MPa", True), ("100 kPa", True), ("1 atm", False), ("2 bar", False),
    ("1–10 bar", False),
])
def test_fixed_pressure_checkpoint(pressure, allowed):
    goal = GoalContract.from_user_message(f"直接执行 Uni-MOF 乙烯乙烷预测 {pressure}")
    assert goal.guard_tool_call(UNIMOF, {"input_path": "sample.cif"})[0] is allowed


def test_only_the_answered_question_is_retired():
    from agents.lifecycle import answered_decision
    decision = dict(source="authenticated_user", decision_id="id", question="Choose a structure", answer="A")
    session = SimpleNamespace(memory=SimpleNamespace(user_preferences={"decision:id": decision}))
    event = dict(kind="user_decision_required", payload=dict(decision_id="id", question=decision["question"]))
    assert answered_decision(event, session)
    assert not answered_decision(dict(event, payload=dict(decision_id="other")), session)
    session._pending_user_interaction = {"params": {"decision_id": "id"}}
    assert not answered_decision(event, session)


@pytest.mark.parametrize("second_pass", [True, False])
def test_one_revision_is_reviewed_before_publication(tmp_path, monkeypatch, second_pass):
    import asyncio
    import api
    from agents.answer_delivery import digest

    root = tmp_path / "u/c/evidence"
    root.mkdir(parents=True)
    source = root / "source.json"
    source.write_text("{}")
    proof = dict(path=str(source), sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    attempts = []

    def evidence(query, answer):
        return dict(event_id=digest(answer), kind="scientific_review", payload=dict(
            question=query, answer=answer, runtime_completed=True, native_bindings=[dict(step_id="score")],
            native_result_sources=[proof], source_gaps=[]))

    async def review(conv, event):
        attempts.append(event["payload"]["answer"])
        passed = second_pass and len(attempts) > 1
        return dict(review_status="verified" if passed else "rejected_content",
                    scientific_review=dict(passed=passed, issues=[] if passed else ["wrong threshold"]))

    monkeypatch.setattr(api, "_review_answer_delivery", review)
    actor = SimpleNamespace(scientific_review_event=evidence, context={}, goal_contract=GoalContract(),
                            _evidence_root=root, task_complete=True,
                            revise_scientific_answer=lambda event, issues: "corrected")
    conv = SimpleNamespace(session=actor, current_uid="turn", username="u", conv_id="c",
                           interrupt_requested=False, interrupt_message="")
    result = asyncio.run(api._gate_answer_delivery(conv, "turn", "question", "candidate"))
    assert attempts == ["candidate", "corrected"]
    assert (result == "corrected") is second_pass
    assert actor.context["answer_delivery"]["revision_of"]
    assert len(list(root.glob("answer-draft-*.json"))) == 2
    assert not actor._active_answer_delivery_id


@pytest.mark.parametrize("tool", ADAPTERS)
def test_installed_membrane_code_uses_release_not_state_directory(tmp_path, monkeypatch, tool):
    import sys
    from agents import installations, membrane

    monkeypatch.setattr(membrane, "installation", lambda *_: {"python": sys.executable})
    result = installations.inspect_installation(tool, {}, AgentConfig(project_root=tmp_path))
    assert result["ok"]
    assert all(Path(row["path"]).parent.parent == Path(membrane.__file__).resolve().parents[1]
               for row in result["implementation_files"])


def test_review_reopens_full_sealed_returned_batch_without_expanding_scope(tmp_path):
    from agents.membrane_results import reviewed_batch
    root = tmp_path / "runs/u/c"
    work = root / "design"
    work.mkdir(parents=True)
    rows = [dict(name=f"r{i}", q4_retention=i/10, cif_path="/omit") for i in range(12)]
    source = work / RESULT
    source.write_text(json.dumps(dict(owner=dict(username="u", conv_id="c"), attempt_id="a",
        job_id="123", tool=DESIGN, physical_validation=False,
        result=dict(mode="archive_screen", qualified=90, candidates=rows))))
    facts = dict(tool=DESIGN, root=str(work), count=12, sample=rows[:3],
                 sources=[dict(path=str(source), size=source.stat().st_size,
                               sha256=hashlib.sha256(source.read_bytes()).hexdigest())])
    node = dict(attempt_id="a", contract=dict(tool=DESIGN), job_ids=["123"],
                validation_dossier=dict(method_facts=dict(membrane_native=facts)))
    packet = reviewed_batch(root, node, facts)
    assert packet["scope"] == "returned_batch_only" and len(packet["rows"]) == 12
    assert packet["rows"][9] == dict(name="r9", q4_retention=0.9)
    assert len(facts["sample"]) == 3
    with pytest.raises(ValueError):
        reviewed_batch(root, dict(node, attempt_id="b"), facts)
    source.write_text(source.read_text().replace("r9", "changed"))
    with pytest.raises(ValueError):
        reviewed_batch(root, node, facts)
