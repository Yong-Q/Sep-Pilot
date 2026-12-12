from types import SimpleNamespace

import pytest

from agents import slurm


def test_cancelled_parent_takes_precedence_over_successful_steps():
    rows = "123.extern|COMPLETED|00:01|nodeA|\n123|CANCELLED|00:02|nodeA|"
    assert slurm._accounting_record(rows, "123") == ["CANCELLED", "00:02", "nodeA"]
    assert slurm._accounting_record(rows.splitlines()[0], "123") is None


@pytest.mark.parametrize("marker,expected", [("91234", "UNKNOWN"), ("123", "COMPLETED")])
def test_done_marker_matches_whole_job_id(tmp_path, monkeypatch, marker, expected):
    monkeypatch.setattr(slurm, "get_config", lambda: SimpleNamespace(project_root=tmp_path))
    monkeypatch.setattr(slurm.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(
        returncode=0, stdout="", stderr=""))
    (tmp_path / "job.done").write_text(marker + "\n")
    assert slurm.check_job_status("123", work_dir=str(tmp_path))["status"] == expected


def test_concurrent_submissions_pass_distinct_immutable_scripts(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path
    from threading import Barrier
    import agents.placement_budget as budget

    monkeypatch.setattr(budget, 'submission_flags', lambda *args, **kwargs: [])
    scripts = [f"#!/bin/sh\necho {i}\n" for i in range(5)]
    barrier = Barrier(len(scripts))
    def scheduler(argv, **kwargs):
        barrier.wait(3)
        script = Path(argv[-1]).read_text()
        job = scripts.index(script) + 1
        return SimpleNamespace(returncode=0, stdout=f"Submitted batch job {job}", stderr="")
    monkeypatch.setattr(slurm.subprocess, 'run', scheduler)
    with ThreadPoolExecutor(max_workers=5) as pool:
        receipts = list(pool.map(lambda script: slurm.submit_sbatch_local(script, str(tmp_path)), scripts))
    assert [r['job_id'] for r in receipts] == list(map(str, range(1, 6)))
    assert [Path(r['script']).read_text() for r in receipts] == scripts
