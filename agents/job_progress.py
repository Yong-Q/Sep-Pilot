"""Read-only, bounded observations. Scheduler ownership stays with JobWatch."""

import re
import subprocess


def seconds(value):
    match = re.fullmatch(r"(?:(\d+)-)?(?:(\d+):)?(\d+):(\d+)", str(value))
    if not match:
        return None
    days, hours, minutes, secs = (int(n or 0) for n in match.groups())
    return ((days * 24 + hours) * 60 + minutes) * 60 + secs


def sample_batch(jobs, states, now):
    """One sstat query per minute for local jobs active for at least 2 minutes."""
    due = []
    for job in jobs:
        key = job.get("job_id", "")
        state = states.get(key, {})
        if (
            job.get("scheduler_host")
            or not re.fullmatch(r"[1-9][0-9]*", key)
            or state.get("raw_status") not in ("R", "RUNNING")
            or (seconds(state.get("elapsed")) or 0) < 120
            or now - job.get("sampled_at", 0) < 60
        ):
            continue
        due.append(key)
    if not due:
        return {}
    last = {job["job_id"]: job.get("sampled_at", 0) for job in jobs}
    due = sorted(due, key=last.get)[:128]
    samples = {k: None for k in due}
    try:
        proc = subprocess.run(
            [
                "sstat",
                "--noheader",
                "--parsable2",
                "--jobs",
                ",".join(k + ".batch" for k in due),
                "--format=JobID,AveCPU,MaxRSS,AveDiskRead,AveDiskWrite",
            ],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if proc.returncode != 0:
            return samples
        for line in proc.stdout.splitlines():
            parts = line.strip().split("|")
            if len(parts) < 5 or not parts[0].endswith(".batch"):
                continue
            key = parts[0][:-6]
            cpu = seconds(parts[1])
            if key not in samples or cpu is None or not parts[2].strip():
                continue
            samples[key] = dict(
                batch_cpu_seconds=cpu,
                max_rss=parts[2][:24],
                read=parts[3][:24],
                written=parts[4][:24],
            )
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return samples


def observe(job, status, samples, now):
    """Record progress and exact Slurm terminal evidence independently of solver results."""
    job.pop("progress_warning", None)
    job.pop("scheduler_exit", None)
    if (status.get("exit_code_source") == "scontrol" and status.get("terminal") is True
            and status.get("job_id") == job.get("job_id")
            and status.get("host") == (job.get("scheduler_host") or "local")
            and isinstance(status.get("exit_code"), str)
            and re.fullmatch(r"[0-9]{1,5}:[0-9]{1,3}", status["exit_code"])):
        job["scheduler_exit"] = dict(source="scontrol", status=status["status"], exit_code=status["exit_code"],
                                     job_id=status["job_id"], host=status["host"],
                                     attempt_id=job.get("attempt_id"), recovery_key=job.get("recovery_key"))
    job["raw_status"] = status.get("raw_status", status.get("status"))
    for field in ("elapsed", "node", "time_limit"):
        job[field] = status.get(field, "")
    if status.get("terminal") or status.get("status") != "RUNNING":
        for field in (
            "batch_sample",
            "sampled_at",
            "low_cpu_since",
            "unchanged_since",
            "progress_alert",
        ):
            job.pop(field, None)
        return
    key = job["job_id"]
    raw = job["raw_status"]
    elapsed = seconds(job["elapsed"])
    limit = seconds(job["time_limit"])
    warning = None
    if raw in ("CG", "COMPLETING"):
        warning = ("cleanup", "Slurm 正在清理作业，等待终态。")
        if elapsed is not None and limit and elapsed >= limit:
            warning = (
                "cleanup_limit",
                "已达到时限，Slurm 正在清理进程。请核对节点状态和原作业回执。",
            )
    else:
        if key in samples:
            previous_time = job.get("sampled_at", now)
            job["sampled_at"] = now
            sample = samples[key]
            prev = job.get("batch_sample") or {}
            if sample is None:
                job.pop("unchanged_since", None)
                job.pop("batch_sample", None)
                job.pop("low_cpu_since", None)
            else:
                job["batch_sample"] = sample
                # A process can get a few CPU seconds before imports stall.
                # Compare observations, not just the lifetime CPU count.
                cpu = sample["batch_cpu_seconds"]
                if prev and cpu == prev["batch_cpu_seconds"]:
                    job.setdefault("unchanged_since", previous_time)
                else:
                    job.pop("unchanged_since", None)
                if cpu <= 1 and prev.get("batch_cpu_seconds", 0) <= 1:
                    job.setdefault("low_cpu_since", now)
                else:
                    job.pop("low_cpu_since", None)
        if (
            elapsed is not None
            and elapsed >= 180
            and (
                now - job.get("low_cpu_since", now) >= 55
                or (
                    now - job.get("unchanged_since", now) >= 115
                    and (job.get("batch_sample") or {}).get(
                        "batch_cpu_seconds", elapsed
                    )
                    < elapsed * 0.02
                )
            )
            and now - job.get("sampled_at", 0) <= 90
            and job.get("batch_sample")
        ):
            warning = (
                "low_batch_cpu",
                f"批处理步累计 CPU 时间仅 {job['batch_sample']['batch_cpu_seconds']} 秒。检查环境启动、共享存储和独立 MPI 步的进度。",
            )
    if warning:
        job["progress_warning"] = dict(
            kind=warning[0], reason=warning[1], terminal=False
        )


def receipt_logs(directory, job_id):
    """Only bounded, local regular files for this exact scheduler receipt."""
    import os
    import stat
    from pathlib import Path
    from .workload_budget import _owned_fd

    if not directory or not re.fullmatch(r"[0-9]+", str(job_id)):
        return {}
    root = Path(directory)
    if not root.is_absolute() or root.resolve() != root:
        return {}
    candidates = [
        (root / f"slurm_{job_id}.err", "stderr_tail"),
        (root / f"slurm_{job_id}.log", "stdout_tail"),
        (root / f"slurm-{job_id}.out", "stdout_tail"),
    ]
    try:
        logs = root / "logs"
        if logs.is_dir() and not logs.is_symlink():
            with os.scandir(logs) as entries:
                for i, entry in enumerate(entries):
                    if i >= 256 or len(candidates) >= 19:
                        break
                    for suffix, key in [("err", "stderr_tail"), ("out", "stdout_tail")]:
                        if entry.name == f"{job_id}.{suffix}" or entry.name.endswith(
                            f"_{job_id}.{suffix}"
                        ):
                            candidates.append((logs / entry.name, key))
    except OSError:
        pass
    out = {}
    for path, key in candidates:
        try:
            fd = _owned_fd(root, path, probe=True)
            try:
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode) or info.st_size < 1:
                    continue
                text = os.pread(fd, 4000, max(0, info.st_size - 4000)).decode(
                    errors="replace"
                )
                out[key] = (out.get(key, "") + text)[-8000:]
            finally:
                os.close(fd)
        except (OSError, ValueError):
            continue
    return out


def cleanup_advisory(raw):
    """Reduce a terminal diagnostic to a bounded repair hint, never a retry."""
    if (
        not isinstance(raw, dict)
        or raw.get("terminal") is not True
        or raw.get("failed") is not True
    ):
        return None
    if (
        raw.get("state_source") != "durable_jobwatch_receipt"
        or raw.get("state") != "TIMEOUT"
        or (raw.get("diagnosis") or {}).get("kind") != "scheduler_cleanup_failure"
        or "JOB NOT ENDING WITH SIGNALS" not in str(raw.get("stderr_tail", ""))
    ):
        return None
    return dict(
        kind="scheduler_cleanup_failure",
        job_id=str(raw["job_id"]),
        solver_failure_proven=False,
        automatic_retry=False,
        scientific_acceptance=False,
        next_action="Preserve this attempt and inspect node health before replanning. "
        "Do not change solver parameters, edit code, reuse incomplete results or retry on a drained node.",
    )
