from types import SimpleNamespace
from agents import job_progress, slurm
from agents.job_watch import JobWatch


def test_low_cpu_probes_are_batched_rate_limited_and_nonterminal(monkeypatch, tmp_path):
    watch = JobWatch(str(tmp_path / "jobs.json"))
    for key in ["21", "22"]:
        watch.register(key, username="user", conv_id="conv")
    ts = [1000.0]
    import time

    monkeypatch.setattr(time, "time", lambda: ts[0])
    data = dict(
        raw_status="R",
        status="RUNNING",
        elapsed="04:00",
        time_limit="20:00",
        node="n1",
        terminal=False,
        failed=False,
    )
    monkeypatch.setattr(slurm, "batch_fetch_states", lambda ids: {k: data for k in ids})
    calls = []

    def sample(args, **kwargs):
        calls.append(args)
        return SimpleNamespace(
            returncode=0,
            stdout="21.batch|00:00:00|30M|1234|0\n22.batch|00:02:00|60M|1234|15\n",
        )

    monkeypatch.setattr(job_progress.subprocess, "run", sample)
    watch._poll_once()
    assert not watch.drain_notifications()
    ts[0] += 5
    watch._poll_once()
    assert len(calls) == 1 and "21.batch,22.batch" in calls[0]
    ts[0] += 60
    watch._poll_once()
    warnings = watch.drain_notifications()
    assert len(warnings) == 1 and warnings[0]["job_id"] == "21"
    assert warnings[0]["kind"] == "job_progress_warning"
    assert not watch.get("21")["terminal"] and not watch.get("21")["failed"]
    watch.ack_notification("21", warnings[0]["notification_id"])
    ts[0] += 61
    watch._poll_once()
    assert not watch.drain_notifications()
    data.update(raw_status="CG", elapsed="20:01")
    watch._poll_once()
    assert watch.get("21")["progress_warning"]["kind"] == "cleanup_limit"
    assert not watch.get("21")["terminal"] and len(calls) == 3


def test_telemetry_is_optional_and_stale_diagnostics_clear():
    state = dict(status="RUNNING", raw_status="R", elapsed="03:00")
    job = dict(job_id="4")
    job_progress.observe(job, state, {"4": dict(batch_cpu_seconds=0)}, 10)
    job_progress.observe(job, state, {"4": dict(batch_cpu_seconds=1)}, 70)
    assert job["progress_warning"]["kind"] == "low_batch_cpu"
    job_progress.observe(job, state, {"4": None}, 131)
    assert not job.get("progress_warning")
    job_progress.observe(job, dict(status="TIMEOUT", terminal=True), {}, 140)
    assert not job.get("batch_sample") and not job.get("progress_warning")
    assert job_progress.seconds("1-03:04:05") == 97445
    assert job_progress.seconds("UNLIMITED") is None


def test_running_probe_limits_bytes_and_does_not_claim_complete_history(tmp_path):
    path = tmp_path / "P_1" / "Output" / "System_0"
    path.mkdir(parents=True)
    (path / "one.data").write_text("x" * 300000 + "\nAverage loading absolute\n")
    stats = slurm._raspa_progress(str(tmp_path))
    assert stats["sample_only"] and stats["sample_offset"] > 0
    assert stats["block_averages"] == 1 and not stats["stalled"]


def test_cdft_diagnosis_uses_local_receipt_not_default_remote(tmp_path, monkeypatch):
    from agents import registry
    from agents.watch_context import set_context, clear_context

    record = dict(
        job_id="42",
        username="alice",
        conv_id="c",
        work_dir=str(tmp_path),
        state="TIMEOUT",
        terminal=True,
        failed=True,
    )
    watch = SimpleNamespace(
        get=lambda job_id: record, mark_diagnosed=lambda job_id: True
    )
    monkeypatch.setattr("agents.job_watch.get_watch", lambda: watch)
    monkeypatch.setattr(
        slurm,
        "diagnose_job",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("unexpected remote call")
        ),
    )
    (tmp_path / "slurm_42.err").write_text("JOB NOT ENDING WITH SIGNALS")
    (tmp_path / "slurm_142.err").write_text("unrelated")
    set_context("alice", "c")
    try:
        result = registry._exec_diagnose_job(dict(job_id="42"))
        assert result["stderr_tail"] == "JOB NOT ENDING WITH SIGNALS"
        assert result["diagnosis"]["kind"] == "scheduler_cleanup_failure"
        assert result["diagnosis"]["solver_failure_proven"] is False
        assert registry._exec_diagnose_job(dict(job_id="42", host="worker"))["blocked"]
    finally:
        clear_context()


def test_unavailable_node_overrides_stale_mixed_state_and_preserves_privacy():
    from agents.node_inventory import parse_sinfo, _attach_node_facts, candidates

    nodes = parse_sinfo("n1|debug|mix|2/6/0/8|16384")
    inventory = dict(
        verified=True,
        stale=False,
        policy=dict(excluded_nodes=[], allowed_states=["mix"]),
        nodes=nodes,
    )
    assert candidates(inventory)
    _attach_node_facts(
        nodes,
        "NodeName=n1 State=MIXED+COMPLETING+DRAIN Reason=Kill task failed (JobId=123456 StepId=batch) RealMemory=16384 AllocMem=2048",
    )
    assert nodes["n1"]["health_issue"] == "task_cleanup_failed"
    assert "123456" not in str(nodes)
    assert not candidates(inventory) and not candidates(inventory, for_queue=True)


def test_repair_actor_rechecks_cleanup_failure_without_planning_code_edits():
    from agents.session import Session

    raw = dict(
        job_id="41",
        terminal=True,
        failed=True,
        state="TIMEOUT",
        state_source="durable_jobwatch_receipt",
        stderr_tail="JOB NOT ENDING WITH SIGNALS",
        diagnosis=dict(kind="scheduler_cleanup_failure"),
    )
    event = dict(
        kind="worker_failure_recovery",
        payload=dict(
            failure_recovery=dict(
                stage="repair", role="repair_planner", incident_id="i"
            ),
            diagnosis=dict(native_failure_facts=[job_progress.cleanup_advisory(raw)]),
        ),
    )
    log = []

    def inspect(tool, args):
        assert tool == "diagnose_job" and args == {"job_id": "41"}
        return raw

    def record(role, tool, args, payload, failed):
        assert role == "patcher"
        log.append(dict(call_id="receipt", failed=failed))

    actor = SimpleNamespace(
        registry=SimpleNamespace(execute_dict=inspect),
        memory=SimpleNamespace(tool_call_log=log, record_tool_call=record),
        _interrupt_requested=lambda: False,
        _checkpoint=lambda *_: None,
    )
    result = Session.run_failure_repair_stage(actor, event)
    assert (
        result["reason"] == "scheduler_cleanup_failure" and not result["retry_granted"]
    )
    assert len(log) == 1 and not log[0]["failed"]
    raw["terminal"] = False
    stale = Session.run_failure_repair_stage(actor, event)
    assert stale["reason"] == "scheduler_evidence_changed" and log[-1]["failed"]


def test_stalled_after_initial_cpu_use_alerts_without_declaring_failure():
    job = dict(job_id="42")
    sample = {"42": dict(batch_cpu_seconds=2)}
    for stamp in (100, 160, 220):
        job_progress.observe(
            job, dict(status="RUNNING", raw_status="R", elapsed="40:00"), sample, stamp
        )
    assert job["progress_warning"]["kind"] == "low_batch_cpu"
    assert job["progress_warning"]["terminal"] is False
    assert "2 秒" in job["progress_warning"]["reason"]
    job_progress.observe(
        job,
        dict(status="RUNNING", raw_status="R", elapsed="41:00"),
        {"42": dict(batch_cpu_seconds=35)},
        280,
    )
    assert not job.get("progress_warning")


def test_local_scheduler_label_roundtrips_without_remote_redirection(monkeypatch):
    from agents import registry
    record = dict(scheduler_host='')
    monkeypatch.setattr('agents.job_watch.get_watch',lambda:SimpleNamespace(get=lambda _:record))
    def observe(key,host,work_dir):
        assert host==''
        return {'host':'local','status':'RUNNING'}
    monkeypatch.setattr(slurm,'check_job_status',observe)
    monkeypatch.setattr(slurm,'diagnose_job',observe)
    for inspect in [registry._exec_check_job,registry._exec_diagnose_job]:
        assert inspect(dict(job_id='42',host='local'))['host']=='local'
        assert inspect(dict(job_id='42',host='worker'))['blocked']
    record['scheduler_host']='remote'
    assert registry._exec_check_job(dict(job_id='42',host='local'))['blocked']
    assert registry._exec_diagnose_job(dict(job_id='42',host='local'))['blocked']
