import hashlib
import os
from types import SimpleNamespace

import pytest
from agents.answer_delivery import interrupted_review, draft_identity, persist_draft


@pytest.mark.parametrize(
    "change",
    [
        "valid",
        "cancelled_lifecycle",
        "cancelled_user",
        "other_goal",
        "other_attempt",
        "other_job",
        "new_turn",
        "blocked",
        "owner_alive",
        "wrong_text",
        "different_source",
        "new_plan",
        "paused",
        "published",
        "missing_approval",
    ],
)
def test_review_resume_is_scoped_to_unfinished_draft(tmp_path, monkeypatch, change):
    uid = "user" if change == "cancelled_user" else "lifecycle:current"
    root = tmp_path / "u" / "c" / "evidence"
    root.mkdir(parents=True)
    table = root.parent / "table.csv"
    table.write_bytes(b"real")
    goal = {"version": 2}
    binding = dict(step_id="s", token="current", attempt_id="a", job_ids=["12"])
    source = dict(path=str(table), sha256=hashlib.sha256(b"real").hexdigest())
    event = dict(
        payload=dict(
            question="question",
            answer="answer",
            runtime_completed=True,
            native_bindings=[binding],
            native_result_sources=[source],
        )
    )
    identity = draft_identity("u", "c", uid, goal, "answer", event)
    record = dict(
        identity,
        phase="verifying",
        review_status="pending",
        owner_pid=421,
        evidence_path=persist_draft(root, identity, "answer", event),
    )
    node = dict(binding, status="succeeded")
    state = dict(username="u", conv_id="c", status="completed", nodes={"s": node})
    actor = SimpleNamespace(
        context={"answer_delivery": record},
        last_text="answer",
        _evidence_root=root,
        _runtime_snapshot=lambda: state,
        goal_contract=SimpleNamespace(to_dict=lambda: goal),
    )

    def probe(pid, sig):
        assert pid == 421 and sig == 0
        if change != "owner_alive":
            raise ProcessLookupError

    monkeypatch.setattr(os, "kill", probe)
    if change.startswith("cancelled"):
        record.update(phase="obsolete", review_status="cancelled")
    if change == "new_turn":
        uid = "next"
    if change == "other_goal":
        goal["version"] = 3
    if change == "other_attempt":
        node["attempt_id"] = "stale"
    if change == "other_job":
        node["job_ids"] = ["13"]
    if change == "wrong_text":
        actor.last_text = "changed"
    if change == "different_source":
        table.write_bytes(b"different")
    if change == "blocked":
        actor._pending_user_interaction = {"question": "approve?"}
    if change == "paused":
        state["user_paused"] = True
    if change == "new_plan":
        node["token"] = "new"
    if change == "published":
        record["phase"] = "published"
    if change == "missing_approval":
        actor._pending_workflow_patch = {"patch_id": "x"}
    expected = (
        ("question", "answer") if change in {"valid", "cancelled_lifecycle"} else None
    )
    assert interrupted_review(actor, "u", "c", uid) == expected
