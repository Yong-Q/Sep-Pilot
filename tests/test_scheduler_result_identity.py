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
