from concurrent.futures import ThreadPoolExecutor
import json
import threading
from types import SimpleNamespace

import pytest

from agents import job_watch, slurm
from agents.watch_context import clear_context, set_context
from tests.test_parallel_workflow import factory


@pytest.mark.parametrize("user,conv", [("other", "session"), ("owner", "other")])
def test_legacy_owner_conflict_preserves_first_receipt(tmp_path, user, conv):
    path = tmp_path / "watch.json"
    path.write_text(json.dumps({"42": {"username": "owner", "conv_id": "session",
                                       "job_id": "42", "work_dir": "first"}}))
    watch = job_watch.JobWatch(str(path))
    with pytest.raises(ValueError, match="conflict"):
        watch.register("42", username=user, conv_id=conv, work_dir="second")
    assert watch.get("42")["work_dir"] == "first"
    watch.register("42", username="owner", conv_id="session", gas="He")
    assert watch.get("42")["gas"] == "He"


def test_concurrent_receipts_cannot_replace_owner(tmp_path, monkeypatch):
    path = str(tmp_path / "jobs.json")
    watches = [job_watch.JobWatch(path) for _ in range(2)]
    barrier = threading.Barrier(2)
    def register(index):
        watch = watches[index]
        load = watch._load
        def synchronize_reads():
            load()
            barrier.wait(5)
        monkeypatch.setattr(watch, "_load", synchronize_reads)
        try:
            watch.register("31", username=f"user{index}", conv_id="session")
        except (ValueError, RuntimeError) as exc:
            assert "conflict" in str(exc)
            return None
        return f"user{index}"
    with ThreadPoolExecutor(2) as pool:
        accepted = [user for user in pool.map(register, range(2)) if user]
    assert len(accepted) == 1
    assert job_watch.JobWatch(path).get("31")["username"] == accepted[0]


def test_remote_collision_keeps_accepted_receipt_and_first_scheduler(tmp_path, monkeypatch):
    watch = job_watch.JobWatch(str(tmp_path / "watch.json"))
    watch.register("42", username="owner", conv_id="session")
    monkeypatch.setattr(job_watch, "get_watch", lambda: watch)
    @slurm._record_submission_receipt
    def remote_submit(script, work_dir):
        return {"submitted": True, "job_id": "42", "host": "second"}
    set_context("owner", "session")
    try:
        receipt = remote_submit("script", str(tmp_path))
    finally:
        clear_context()
    assert receipt["submitted"] is True and receipt["job_id"] == "42"
    assert "conflict" in receipt["receipt_error"]
    assert not watch.get("42").get("scheduler_host")


def test_remote_poll_and_cancel_target_registered_scheduler(tmp_path, monkeypatch):
    watch = job_watch.JobWatch(str(tmp_path / "watch.json"))
    watch.register("42", username="owner", conv_id="session", scheduler_host="second")
    watch = job_watch.JobWatch(str(tmp_path / "watch.json"))
    commands = []
    def scheduler(argv, **kwargs):
        commands.append(argv)
        if argv[0] == "ssh":
            return SimpleNamespace(returncode=0, stdout="RUNNING|0:01|node|None", stderr="")
        return SimpleNamespace(returncode=0, stdout="COMPLETED|0:01|local|None", stderr="")
    monkeypatch.setattr(slurm.subprocess, "run", scheduler)
    monkeypatch.setattr(slurm, "batch_fetch_states", lambda *_: pytest.fail("remote job queried locally"))
    watch._poll_once()
    assert watch.get("42")["state"] == "RUNNING"
    assert not watch.cancel("42", host="wrong", control_root=tmp_path)["request_sent"]
    assert watch.cancel("42", control_root=tmp_path)["request_sent"]
    assert all(cmd[:2] == ["ssh", "second"] for cmd in commands)
    assert [cmd[-1] for cmd in commands].count("scancel 42") == 1


def test_tool_checks_follow_receipt_and_reject_another_host(tmp_path, monkeypatch):
    from agents import registry
    watch = job_watch.JobWatch(str(tmp_path / "watch.json"))
    watch.register("42", scheduler_host="second", username="owner", conv_id="session")
    monkeypatch.setattr(job_watch, "get_watch", lambda: watch)
    monkeypatch.setattr(slurm, "check_job_status", lambda job_id, **kw: {"host": kw["host"]})
    assert registry._exec_check_job({"job_id": "42"})["host"] == "second"
    assert registry._exec_check_job({"job_id": "42", "host": "other"})["blocked"]


def test_dag_keeps_collision_for_reconciliation_without_following_same_id(factory):
    from tests.test_parallel_workflow import node, eventually
    rt = factory([node("calc", tool="run_henry", args={"cif": "x.cif", "gas": "Kr", "temperature": 298},
                       outputs=["result.csv"])])
    rt.main.registry.get("run_henry").execute = lambda args: {
        "submitted": True, "job_id": "42", "host": "second", "receipt_error": "watch registration conflict",
        "monitor_registered": False}
    rt.start(1)
    rt.tick()
    eventually(lambda: rt.snapshot()["status"] == "needs_user")
    assert rt.snapshot()["nodes"]["calc"]["status"] == "uncertain"
    assert rt.store.snapshot()["leases"]


def test_remote_retarget_never_uses_local_controls(tmp_path, monkeypatch):
    from agents import job_control, resource_review
    watch = job_watch.JobWatch(str(tmp_path / "watch.json"))
    watch.register("42", scheduler_host="second", username="owner", conv_id="session")
    monkeypatch.setattr(job_watch, "get_watch", lambda: watch)
    monkeypatch.setattr(slurm.subprocess, "run", lambda *_a, **_kw: pytest.fail("local scontrol"))
    assert resource_review.assess_job_resources("42")["error"]
    outcome = job_control.retarget_queued_job("42", "node", "compute", "owner", "session", tmp_path)
    assert outcome["blocked"] and not outcome["executed"]


def test_legacy_import_cannot_replace_newer_store_owner(tmp_path, monkeypatch):
    import os
    path = tmp_path / "watch.json"
    legacy = tmp_path / "older-format.json"
    for file, user in [(path, "owner"), (legacy, "other")]:
        file.write_text(json.dumps({"42": {"job_id": "42", "username": user, "conv_id": "session",
                                          "updated_at": "2026", "diagnosed": False}}))
    os.utime(path, (100,100))
    os.utime(legacy, (200,200))
    monkeypatch.setattr(job_watch, "WATCH_FILE", str(path))
    monkeypatch.setattr(job_watch, "LEGACY_WATCH_FILE", str(legacy))
    assert job_watch.JobWatch(str(path)).get("42")["username"] == "owner"


def test_unregistered_acceptance_cannot_be_settled_from_coincident_numeric_id(tmp_path):
    from agents.recovery import RecoveryGate
    gate = RecoveryGate(path=tmp_path / "recovery.json")
    attempt, _ = gate.claim("task", "run_henry", {}, "fingerprint")
    gate.outcome("task", attempt, {"submitted": True, "job_id": "42", "host": "second",
                                   "monitor_registered": False, "receipt_error": "registration conflict"})
    gate.sync_jobs([{"job_id": "42", "state": "COMPLETED", "terminal": True, "failed": False}])
    entry = gate.snapshot()["task"]
    assert entry["job_ids"] == ["42"]
    assert entry["status"] == "uncertain"
    assert gate.claim("task", "run_henry", {}, "fingerprint")[0] is None
