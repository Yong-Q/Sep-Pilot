"""An approved downstream edit must not start a second result-review actor."""
import asyncio
import copy
from types import SimpleNamespace

import pytest

from agents.lifecycle import LifecycleStore, defer_native_job_notice, owner_review_for_job_notice
from agents.membrane import DESIGN
from agents.parallel_workflow import WorkflowStore
from agents.state_io import json_transaction
from agents.workflow_review_stage import WorkflowReviewStage


@pytest.fixture
def review_case(tmp_path, monkeypatch):
    import api

    owner = dict(username="u", conv_id="c")
    root = tmp_path / "u/c"
    root.mkdir(parents=True)
    mailbox = LifecycleStore(root / "lifecycle.json")
    mailbox.initialize()
    store = WorkflowStore(tmp_path / "workflows.json")
    workflow = store.identity(**owner)
    job = dict(**owner, job_id="42", attempt_id="attempt", recovery_key="r", tool=DESIGN,
               state="COMPLETED", terminal=True, failed=False)
    contract = dict(step_id="screen", agent="analyst", tool=DESIGN, arguments={"top_k": 6},
                    depends_on=[], expected_outputs=[])
    dossier = dict(step_id="screen", attempt_id="attempt", tool=DESIGN, verdict="pass", evidence_call_id="d")
    node = dict(contract=contract, token="token", attempt_id="attempt", job_ids=["42"], recovery_key="r",
                status="prefinish", tool_returned=True, jobs_confirmed_terminal=True, validation_dossier=dossier,
                result_ref={"call_id": "p"})
    approved = dict(version=2, execution_authorized=True, approved_plan_version=2, approved_nodes=[contract])
    goal = SimpleNamespace(version=2, to_dict=lambda: copy.deepcopy(approved))
    state = dict(**owner, nodes={"screen": node}, status="active", plan_version=2, goal_contract=approved)
    with json_transaction(store.path) as data:
        data["workflows"] = {workflow: state}
    snapshot = lambda: store.snapshot(workflow)
    actor = SimpleNamespace(_current_line_id="c", _runtime_snapshot=snapshot, _api_turn_id="user",
                            goal_contract=goal, _pending_user_interaction=None, _pending_workflow_patch=None,
                            _awaiting_plan_approval=False, _interrupt_requested=lambda: False,
                            context=dict(last_authenticated_user_input=dict(turn_id="edit", goal_version=2)),
                            _control_source=dict(origin="user", goal_version=2, owner=owner, turn_id="edit"))
    conv = SimpleNamespace(**owner, current_uid="user", session=actor, interrupt_message="",
                           interrupt_requested=False, is_processing=False, last_progress_at=0)
    runtime = SimpleNamespace(**owner, root=root, main=actor, store=store, workflow_id=workflow,
                              snapshot=snapshot, futures={}, tick=lambda *a: None, flush_events=lambda: None)
    monkeypatch.setattr(api, "_ensure_workflow_runtime", lambda c: runtime)
    monkeypatch.setattr(api, "_watch", SimpleNamespace(list=lambda: [job]))
    calls = []

    async def main(*args):
        calls.append("main")

    monkeypatch.setattr(api, "_reserve_and_schedule_lifecycle_main", main)
    monkeypatch.setattr(api, "_schedule_lifecycle", lambda coro: (coro.close(), calls.append("scheduled")))
    identifier = mailbox.emit("job_completed", {"job": job})
    return conv, runtime, mailbox, identifier, calls


def _dispatch(case):
    import api

    conv, _, mailbox, identifier, _ = case
    asyncio.run(api._dispatch_conversation_lifecycle("u", conv, mailbox))
    return mailbox.snapshot()["events"][identifier]


def _pending_edit(conv, runtime):
    conv.is_processing = True
    with json_transaction(runtime.store.path) as data:
        state = data["workflows"][runtime.workflow_id]
        state.update(status="needs_user", plan_version=1, pause_kind="failure",
                     pause_reason="scientific contract changed; approved plan reconciliation required")
        state["goal_contract"].update(version=1, approved_plan_version=1)


def test_active_user_edit_defers_success_only_until_owner_takes_over(review_case):
    conv, runtime, _, _, calls = review_case
    _pending_edit(conv, runtime)
    notice = _dispatch(review_case)
    assert notice["main_chat"] == notice["supervisor"] == "pending" and not calls
    conv.is_processing = False
    with json_transaction(runtime.store.path) as data:
        state = data["workflows"][runtime.workflow_id]
        state.update(status="active", plan_version=2, goal_contract=conv.session.goal_contract.to_dict())
        state.pop("pause_kind")
        state.pop("pause_reason")
    notice = _dispatch(review_case)
    assert notice["main_chat"] == notice["supervisor"] == "delivered" and not calls
    assert notice["main_chat_receipt"]["status"] == "notification_only"
    assert len(runtime.snapshot()["scientific_owner_reviews"]) == 1


def test_failed_edit_keeps_normal_recovery_notice(review_case):
    conv, runtime, _, _, calls = review_case
    _pending_edit(conv, runtime)
    conv.is_processing = False
    assert _dispatch(review_case)["supervisor"] == "processing"
    assert calls == ["scheduled"]


@pytest.mark.parametrize("change", ["failure", "unknown", "job_owner", "attempt", "recovery", "dossier",
                                    "other_turn", "system", "requires_user", "user_pause", "other_reason"])
def test_unrelated_or_failed_event_is_not_deferred(review_case, change):
    conv, runtime, mailbox, identifier, _ = review_case
    _pending_edit(conv, runtime)
    event = mailbox.snapshot()["events"][identifier]
    state = runtime.snapshot()
    job = event["payload"]["job"]
    if change == "failure":
        event["kind"] = "job_failed"
    elif change == "unknown":
        job["state"] = "UNKNOWN"
    elif change == "job_owner":
        job["username"] = "foreign"
    elif change == "attempt":
        job["attempt_id"] = "other"
    elif change == "recovery":
        job["recovery_key"] = "other"
    elif change == "dossier":
        state["nodes"]["screen"]["validation_dossier"]["verdict"] = "invalid"
    elif change == "other_turn":
        conv.current_uid = "other"
    elif change == "system":
        conv.session._control_source["origin"] = "system"
    elif change == "requires_user":
        event["payload"]["requires_user"] = True
    elif change == "user_pause":
        state["user_paused"] = True
    elif change == "other_reason":
        state["pause_reason"] = "failed"
    assert not defer_native_job_notice(event, state, conv)


def test_provisional_notice_preserves_supervisor_then_acknowledges_progress(review_case):
    _, runtime, mailbox, identifier, calls = review_case
    assert mailbox.claim(identifier, "supervisor")
    mailbox.provisional(identifier, {"next_action": "advance_dependencies"})
    notice = _dispatch(review_case)
    assert notice["supervisor"] == "processing" and notice["main_chat"] == "pending" and not calls
    ticket = owner_review_for_job_notice(notice, runtime.snapshot())
    assert WorkflowReviewStage(runtime).current_event(ticket)
    mailbox.receipt(identifier, "supervisor", "delivered", {"next_action": "advance_dependencies"})
    final = _dispatch(review_case)
    assert final["main_chat"] == "delivered" and not calls
    assert ticket["event_id"] in final["main_chat_receipt"]["evidence_refs"]


@pytest.mark.parametrize("receipt", [
    {"next_action": "diagnose_and_fix"},
    {"next_action": "advance_dependencies", "scientific_review": {"passed": False}},
    {"next_action": "advance_dependencies", "suggested_changes": ["check"]},
])
def test_nontrivial_supervisor_decision_still_reaches_main(review_case, receipt):
    _, _, mailbox, identifier, calls = review_case
    mailbox.receipt(identifier, "supervisor", "delivered", receipt)
    assert _dispatch(review_case)["main_chat"] == "pending"
    assert calls == ["main"]
