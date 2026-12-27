"""Recovery of a dead plotting process before its first model reply."""
import copy
import hashlib
import json
import os
from pathlib import Path
import time

import pytest

from agents import figure_orphan_recovery as recovery
from agents.state_io import json_transaction
from tests.test_readonly_orphan_recovery import factory, DEAD_PID, node


@pytest.fixture
def interrupted(factory, tmp_path):
    output = tmp_path / "runs/tester/c1/plots"
    figure = dict(step_id="plot", agent="analyst", tool="generate_result_figures",
                  arguments=dict(source_steps=["source"], output_dir=str(output), title="Pair", instructions="Plot values"),
                  depends_on=["source"], expected_outputs=[dict(kind="directory", path=str(output),
                                                               pattern="*.png", min_count=1)])
    rt = factory([node("source"), figure])
    rt.main.goal_contract.execution_mode = "workflow"
    rt.start(1)
    with json_transaction(rt.store.path) as data:
        source = data["workflows"][rt.workflow_id]["nodes"]["source"]
        source.update(status="succeeded", phase="finish", job_ids=[], token="source-token",
                      result_ref=dict(call_id="parent"))
    ticket = rt.store.claim(rt.workflow_id, "plot")
    token = ticket["token"]
    cp = rt.root / "workers" / hashlib.sha256(b"plot").hexdigest()[:24] / "session_checkpoint.json"
    cp.parent.mkdir(parents=True)
    context = dict(assigned_node=ticket["contract"], dependency_results={
        "source": dict(call_id="parent", job_ids=[], path_manifest=None, status="succeeded")})
    cp.write_text(json.dumps(dict(owner=dict(username=rt.username, conv_id=rt.conv_id, step_id="plot"),
                                  context=context, checkpoint_at=time.time(),
                                  checkpoint_reason="before_assigned_tool", memory=dict(tool_call_log=[]),
                                  goal_contract=rt.main.goal_contract.to_dict())))
    output.mkdir(mode=0o700)
    with json_transaction(rt.store.path) as data:
        item = data["workflows"][rt.workflow_id]["nodes"]["plot"]
        item.update(status="uncertain", owner_pid=DEAD_PID, dispatch_phase="entered_tool",
                    started_at=time.time()-2, updated_at=time.time(), error=recovery._ORPHAN, checkpoint_path=str(cp),
                    output_baseline={str(output): None})
        data["leases"][token]["owner_pid"] = DEAD_PID
    rt.store.pause(rt.workflow_id, recovery._REASON, kind="reconciliation", step_id="plot")
    return rt, rt.snapshot()["nodes"]["plot"], output


def test_resume_only_the_unpublished_plot_through_normal_claim(interrupted, monkeypatch):
    rt, old, output = interrupted
    before = rt.snapshot()["nodes"]["source"]
    inode = output.stat().st_ino
    calls = []

    def worker(step, ticket):
        calls.append((step, ticket))
        rt.store.update(rt.workflow_id, step, ticket["token"],
                        dict(status="prefinish", tool_returned=True), release=True)

    monkeypatch.setattr(rt, "_worker", worker)
    rt.tick()
    for future in rt.futures.values():
        future.result(timeout=5)
    assert len(calls) == 1
    step, ticket = calls[0]
    assert step == "plot" and ticket["token"] != old["token"]
    archive = Path(ticket["figure_orphan_recovery"]["archive"])
    assert archive.stat().st_ino == inode and not output.exists()
    assert ticket["attempt_history"][-1]["token"] == old["token"]
    assert rt.snapshot()["nodes"]["source"] == before
    assert old["token"] not in rt.store.snapshot()["leases"]
    assert not recovery.recover_empty_figure(rt, step, old)


@pytest.mark.parametrize("change", ["owner", "approval", "lease", "control", "source", "stage",
                                    "existing", "symlink", "used", "returned", "job", "repeat",
                                    "paused", "other_blocker", "alive", "different_tool"])
def test_no_replay_without_exclusive_unpublished_proof(interrupted, change):
    rt, old, output = interrupted
    with json_transaction(rt.store.path) as data:
        state = data["workflows"][rt.workflow_id]
        plot = state["nodes"]["plot"]
        if change == "owner":
            state["username"] = "other"
        elif change == "approval":
            rt.main.goal_contract.version += 1
        elif change == "lease":
            data["leases"]["second"] = copy.deepcopy(data["leases"][old["token"]])
        elif change == "source":
            state["nodes"]["source"]["result_ref"]["call_id"] = "changed"
        elif change == "stage":
            name = hashlib.sha256(f"report-stage:plot:{old['token']}:plot".encode()).hexdigest()[:24]
            checkpoint = rt.root / "workers" / name / "session_checkpoint.json"
            checkpoint.parent.mkdir()
            checkpoint.write_text("{}")
        elif change == "existing":
            plot["output_baseline"][str(output)] = {"size": 0}
        elif change == "symlink":
            output.rename(output.with_name("real"))
            output.symlink_to(output.with_name("real"), target_is_directory=True)
        elif change == "used":
            (output / "attempt-1").mkdir()
        elif change == "returned":
            plot["tool_returned"] = True
        elif change == "job":
            plot["job_ids"] = ["42"]
        elif change == "repeat":
            plot["figure_orphan_recovery"] = {"previous_token": "older"}
        elif change == "paused":
            state["user_paused"] = True
        elif change == "other_blocker":
            state["branch_blockers"]["other"] = {"reason": "failed"}
        elif change == "alive":
            plot["owner_pid"] = os.getpid()
        elif change == "different_tool":
            plot["contract"]["tool"] = "write_file"
    snapshot = rt.store.snapshot()
    assert not recovery.recover_empty_figure(rt, "plot", old, lambda: change != "control")
    assert output.exists() and rt.store.snapshot() == snapshot


def test_interrupted_archive_commit_resumes_same_inode_once(interrupted, monkeypatch):
    rt, old, output = interrupted
    original = recovery._retain

    def interrupt(*args):
        original(*args)
        raise OSError("simulated interruption after rename")

    monkeypatch.setattr(recovery, "_retain", interrupt)
    assert not recovery.recover_empty_figure(rt, "plot", old)
    intent = rt.snapshot()["nodes"]["plot"]["figure_recovery_intent"]
    assert not output.exists() and Path(intent["archive"]).stat().st_ino == intent["directory"]["inode"]
    monkeypatch.setattr(recovery, "_retain", original)
    assert recovery.recover_empty_figure(rt, "plot", old) == intent
    assert rt.snapshot()["nodes"]["plot"]["status"] == "pending"
    assert not recovery.recover_empty_figure(rt, "plot", old)



def test_archive_collision_never_overwrites_existing_evidence(interrupted):
    rt, old, output = interrupted
    archive = output.with_name(".interrupted-figure-" + hashlib.sha256(old["token"].encode()).hexdigest()[:24])
    archive.mkdir()
    (archive / "evidence").write_text("old")
    assert not recovery.recover_empty_figure(rt, "plot", old)
    assert output.is_dir() and (archive / "evidence").read_text() == "old"
    assert rt.snapshot()["nodes"]["plot"] == old


def test_revoked_control_after_rename_keeps_lease_and_blocks_retry(interrupted, monkeypatch):
    rt, old, output = interrupted
    original = recovery._retain
    allowed = True

    def revoke(*args):
        nonlocal allowed
        original(*args)
        allowed = False

    monkeypatch.setattr(recovery, "_retain", revoke)
    assert not recovery.recover_empty_figure(rt, "plot", old, lambda: allowed)
    state = rt.snapshot()
    assert state["nodes"]["plot"]["status"] == "uncertain" and state["status"] == "needs_user"
    assert old["token"] in rt.store.snapshot()["leases"]
    assert Path(state["nodes"]["plot"]["figure_recovery_intent"]["archive"]).is_dir()


def test_changed_directory_between_transactions_blocks_retry(interrupted, monkeypatch):
    rt, old, output = interrupted
    original = recovery._recover

    def replace(*args, commit):
        if commit:
            output.rename(output.with_name("archived"))
            output.mkdir(mode=0o700)
        return original(*args, commit=commit)

    monkeypatch.setattr(recovery, "_recover", replace)
    assert not recovery.recover_empty_figure(rt, "plot", old)
    assert output.is_dir() and rt.snapshot()["nodes"]["plot"]["status"] == "uncertain"


@pytest.fixture
def revised(interrupted):
    from types import SimpleNamespace
    from agents.workflow_user_control import bind_api_workflow_control

    rt, old, output = interrupted
    initial = rt.snapshot()["goal_contract"]
    message = "继续，用已经完成的结果完成图和报告，换个新目录重新出图。不要重跑计算。"
    assert rt.main.goal_contract.apply_user_message(message)
    stamp = time.time()
    latest = dict(text=message, time=stamp, goal_version=rt.main.goal_contract.version)
    rt.main.context["last_authenticated_user_input"] = latest
    owner = dict(username=rt.username, conv_id=rt.conv_id)
    conv = SimpleNamespace(**owner, session=rt.main)
    bind_api_workflow_control(conv, rt.main)
    checkpoint = dict(owner=owner, goal_contract=rt.main.goal_contract.to_dict(),
                      context=dict(last_authenticated_user_input=latest), checkpoint_at=stamp)
    (rt.root / "session_checkpoint.json").write_text(json.dumps(checkpoint))
    return rt, old, output, initial, conv


def test_new_user_goal_retires_attempt_without_moving_or_dispatching(revised, monkeypatch):
    rt, old, output, initial, _ = revised
    inode = output.stat().st_ino
    before = rt.snapshot()["nodes"]["source"]
    monkeypatch.setattr(rt.pool, "submit", lambda *args: pytest.fail("unexpected dispatch"))
    rt.tick()
    state = rt.snapshot()
    stopped = state["nodes"]["plot"]
    assert state["status"] == "needs_user" and state["pause_kind"] == "user_change"
    assert stopped["status"] == "failed" and stopped["phase"] == "stopped"
    assert state["goal_contract"] == initial and state["nodes"]["source"] == before
    assert stopped["dispatch_phase"] == "retired_before_sandbox"
    assert stopped["figure_retirement"]["previous_dispatch_phase"] == "entered_tool"
    assert stopped["tool_returned"] is False
    assert stopped["figure_retirement"]["retry_granted"] is False
    assert stopped["figure_retirement"]["sandbox_executed"] is False
    assert stopped["figure_retirement"]["scientific_acceptance"] is False
    assert old["token"] not in rt.store.snapshot()["leases"]
    assert not rt.store.claim(rt.workflow_id, "plot")
    assert output.stat().st_ino == inode and not list(output.iterdir())
    assert not list(output.parent.glob(".interrupted-figure-*"))
    assert not recovery.recover_empty_figure(rt, "plot", old, previous_goal=initial)


@pytest.mark.parametrize("change", [
    "no_control", "revoked", "no_message", "wrong_owner", "wrong_time", "wrong_version",
    "different_approval", "different_plan", "stale_checkpoint", "no_replay", "contribution", "staged",
])
def test_new_goal_requires_authentication_and_original_empty_attempt(revised, change):
    rt, old, output, initial, conv = revised
    message = rt.main.context["last_authenticated_user_input"]
    checkpoint = rt.root / "session_checkpoint.json"
    if change == "no_control":
        del rt.main._native_workflow_control
    elif change == "revoked":
        conv.interrupt_requested = True
    elif change == "no_message":
        rt.main.context.pop("last_authenticated_user_input")
    elif change == "wrong_owner":
        data = json.loads(checkpoint.read_text())
        data["owner"]["username"] = "other"
        checkpoint.write_text(json.dumps(data))
    elif change == "wrong_time":
        message["time"] = old["started_at"] - 1
    elif change == "wrong_version":
        message["goal_version"] -= 1
    elif change == "different_approval":
        rt.main.goal_contract.approved_nodes[0]["arguments"]["path"] = "other"
    elif change == "different_plan":
        rt.main.goal_contract.approved_plan_version += 1
    elif change == "stale_checkpoint":
        checkpoint.write_text("{}")
    elif change == "no_replay":
        rt.main.goal_contract.directives.pop()
    elif change == "contribution":
        (output / "attempt-1").mkdir()
    elif change == "staged":
        with json_transaction(rt.store.path) as data:
            data["workflows"][rt.workflow_id]["nodes"]["plot"]["figure_recovery_intent"] = {"x": 1}
    before = rt.store.snapshot()
    assert not recovery.recover_empty_figure(rt, "plot", old, previous_goal=initial)
    assert rt.store.snapshot() == before and output.is_dir()
