from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from agents import slurm


@pytest.fixture
def submission_environment(monkeypatch, tmp_path):
    from agents import placement_budget
    monkeypatch.setattr(placement_budget, "submission_flags", lambda *args, **kwargs: [])
    monkeypatch.setattr(placement_budget, "memory_ceiling", lambda *args, **kwargs: None)
    monkeypatch.setattr(placement_budget, "project_policy", lambda: {})
    monkeypatch.setattr(slurm, "get_config", lambda: SimpleNamespace(project_root=tmp_path))


@pytest.mark.parametrize("entrypoint", [slurm.submit_job, slurm.submit_and_wait, slurm.submit_and_return])
@pytest.mark.parametrize("mode,command", [("auto", "sbatch"), ("remote", "ssh")])
def test_timeout_preserves_uncertainty_without_retry(
        tmp_path, monkeypatch, submission_environment, entrypoint, mode, command):
    calls = []
    def timeout(argv, **kwargs):
        calls.append(argv[0])
        raise subprocess.TimeoutExpired(argv, 30)

    monkeypatch.setattr(slurm.subprocess, "run", timeout)
    receipt = entrypoint("ack", "true", str(tmp_path), mode=mode)

    assert calls == [command]
    assert receipt["status"] == "submission_unknown"
    assert receipt["uncertain"] is True
    assert not receipt.get("failed")
    assert Path(receipt["script"]).is_file()


@pytest.mark.parametrize("mode", ["local", "remote", "auto"])
def test_default_log_directory_exists_when_scheduler_opens_streams(
        tmp_path, monkeypatch, submission_environment, mode):
    calls = []
    def scheduler(argv, **kwargs):
        calls.append(argv[0])
        if mode == "auto" and argv[0] == "sbatch":
            raise FileNotFoundError("sbatch is not installed locally")
        # A scheduler must open the default streams before the script starts.
        assert (tmp_path / "fresh" / "logs").is_dir()
        return SimpleNamespace(returncode=0, stdout="Submitted batch job 123\n", stderr="")

    monkeypatch.setattr(slurm.subprocess, "run", scheduler)
    receipt = slurm.submit_job("logs", "true", str(tmp_path / "fresh"), mode=mode)

    assert receipt["job_id"] == "123"
    assert calls == {"local": ["sbatch"], "remote": ["ssh"], "auto": ["sbatch", "ssh"]}[mode]
