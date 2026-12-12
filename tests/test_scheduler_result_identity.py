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


def test_other_jobs_results_do_not_override_conflicting_marker(tmp_path, monkeypatch):
    monkeypatch.setattr(slurm, "get_config", lambda: SimpleNamespace(project_root=tmp_path))
    monkeypatch.setattr(slurm.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(
        returncode=0, stdout="", stderr=""))
    monkeypatch.setattr(slurm, "_all_pressures_zero_loading", lambda *args: False)
    (tmp_path / 'job.done').write_text('1234')
    assert slurm.check_job_status("123", work_dir=str(tmp_path))["status"] == "UNKNOWN"


def test_archive_preserves_script_in_submission_receipt(tmp_path):
    from agents.attempt_evidence import preserve_attempt_logs
    work = tmp_path / 'work'
    work.mkdir()
    (work / 'submit.sh').write_text('first attempt')
    correct = work / 'submit-second.sh'
    correct.write_text('second attempt')
    receipt = preserve_attempt_logs({'attempt_id': 'abc123',
                                     'last_result': {'work_dir': str(work), 'script': str(correct)}}, tmp_path)
    assert [item['source'] for item in receipt['files']] == [str(correct)]


@pytest.mark.parametrize('source,stdout,expected', [
    ('999', 'GCMC isotherm job completed', 'UNKNOWN'),
    ('123', 'starting analysis', 'UNKNOWN'),
    ('123', 'GCMC isotherm job completed', 'COMPLETED'),
    ('123', 'GCMC batch job completed for 2 CIFs x 3 gases', 'COMPLETED'),
])
def test_unaccounted_job_requires_its_own_finish_evidence(tmp_path, monkeypatch, source, stdout, expected):
    monkeypatch.setattr(slurm, 'get_config', lambda: SimpleNamespace(project_root=tmp_path))
    monkeypatch.setattr(slurm.subprocess, 'run', lambda *args, **kwargs: SimpleNamespace(
        returncode=0, stdout='', stderr=''))
    data = tmp_path / 'P_1' / 'Output' / 'System_0'
    data.mkdir(parents=True)
    (data / 'old.data').write_text('Average loading absolute 1.5\n')
    logs = tmp_path / 'logs'
    logs.mkdir()
    (logs / f'gcmc_{source}.out').write_text(stdout + '\n')
    (logs / 'gcmc_999.err').write_text('FATAL unrelated failure\n')
    result = slurm.check_job_status('123', work_dir=str(tmp_path))
    assert result['status'] == expected
    assert not result['failed'] and not result.get('error')


def test_unaccounted_job_without_workspace_remains_unconfirmed(tmp_path, monkeypatch):
    monkeypatch.setattr(slurm, 'get_config', lambda: SimpleNamespace(project_root=tmp_path))
    monkeypatch.setattr(slurm.subprocess, 'run', lambda *args, **kwargs: SimpleNamespace(
        returncode=0, stdout='', stderr=''))
    monkeypatch.setattr(slurm, '_all_pressures_zero_loading', lambda *args: pytest.fail('no work directory'))
    result = slurm.check_job_status('123')
    assert result['status'] == 'UNKNOWN' and not result['failed']


def test_unaccounted_remote_job_uses_remote_exact_id_logs(tmp_path, monkeypatch):
    monkeypatch.setattr(slurm, 'get_config', lambda: SimpleNamespace(project_root=tmp_path))
    def scheduler(argv, **kwargs):
        stdout = ''
        if argv[0] == 'ssh' and 'for f in' in argv[-1]:
            assert argv[1] == 'compute-host'
            assert '*_123.out' in argv[-1] and '*_123.err' in argv[-1]
            stdout = 'GCMC isotherm job completed\n'
        return SimpleNamespace(returncode=0, stdout=stdout, stderr='')
    monkeypatch.setattr(slurm.subprocess, 'run', scheduler)
    assert slurm.check_job_status('123', host='compute-host', work_dir='/work/a b')['status'] == 'COMPLETED'
