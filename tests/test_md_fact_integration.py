"""Native MD facts reach production inspection; synthetic log fixtures only."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agents.result_validation import build_validation_dossier


def native_log(force, pressure, stop):
    return f'''Setting up cg style minimization ...
Unit style : real
Step Temp TotEng Press Volume
1 0 677.3576 {pressure} 16755.846
Loop time of 1 on 1 procs for 1 steps
100% CPU use with 1 MPI tasks x no OpenMP threads
Minimization stats:
Stopping criterion = {stop}
Energy initial, next-to-last, final = 678 677.357595995 677.357595995
Force two-norm initial, final = {force} {force}
Force max component initial, final = 14.3773 14.3773
Final line search alpha, max atom move = 3e-11 4e-10
Iterations, force evaluations = 1 43
MPI task timing breakdown:
'''


@pytest.fixture
def md_run(tmp_path):
    root = tmp_path / 'owned-md'; root.mkdir()
    (root / 'md_result.json').write_text(json.dumps({'success': True, 'energy': 677.357595995, 'mode': 'single'}))
    text = native_log('.282444', '-22.888999', 'energy tolerance') + native_log('14.3778', '-19.611668', 'linesearch alpha is zero')
    (root / 'solver.log').write_text(text)
    return root


def node(root, mode='single'):
    return {'workflow_id': 'owned-workflow', 'step_id': 'md', 'plan_version': 1,
        'contract': {'tool': 'run_md_optimize', 'arguments': {'output_dir': str(root), 'mode': mode},
                     'expected_outputs': [str(root / 'md_result.json')]},
        'result': {'work_dir': str(root)}, 'path_manifest': {'result_dir': str(root)}}


def test_dossier_contains_last_stage_facts_without_calling_parse_success_convergence(md_run, tmp_path):
    dossier = build_validation_dossier(node(md_run), 'attempt', tmp_path / 'evidence')
    assert dossier['schema_version'] >= 3
    facts = dossier['method_facts']['md_native']
    assert facts['mode'] == 'single'
    assert facts['adapter_reported_success'] is True
    final = facts['solver_log']['final_minimization']
    assert final['force_two_norm_final'] == 14.3778 and final['native_tolerance_stop'] is False
    assert facts['solver_log']['final_minimization_thermo']['values']['Press'] == -19.611668
    assert facts['line_refs']['final_minimization']['sha256'] == hashlib.sha256((md_run / 'solver.log').read_bytes()).hexdigest()
    assert dossier['requires_agent_review'] is True
    assert 'converged' not in facts


def test_md_mode_labels_minimization_scope_and_keeps_original_result(md_run, tmp_path):
    original = (md_run / 'md_result.json').read_bytes()
    facts = build_validation_dossier(node(md_run, 'md'), 'attempt', tmp_path / 'evidence')['method_facts']['md_native']
    assert facts['mode'] == 'md'
    assert 'minimization' in facts['thermo_scope'] and 'NPT' in facts['thermo_scope']
    assert (md_run / 'md_result.json').read_bytes() == original


def test_schema_upgrade_writes_new_evidence_without_overwriting_old(md_run, tmp_path, monkeypatch):
    import agents.result_validation as module
    with monkeypatch.context() as patch:
        patch.setattr(module, 'VALIDATION_SCHEMA_VERSION', 2)
        old = build_validation_dossier(node(md_run), 'attempt', tmp_path / 'evidence')
    original = Path(old['evidence_path']).read_bytes()
    new = build_validation_dossier(node(md_run), 'attempt', tmp_path / 'evidence')
    assert old['evidence_call_id'] != new['evidence_call_id']
    assert Path(old['evidence_path']).read_bytes() == original


def test_legacy_mode_comes_from_exact_submission_parameters_not_assumptions(md_run):
    from bimem_agent.result_inspector import inspect_md_run
    (md_run / 'md_result.json').write_text('{"success": true, "energy": 677.3576}')
    (md_run / 'submit.sh').write_text("#!/bin/bash\npython /owned/tools/md_runtime.py --parameters '{\"mode\":\"single\"}'\n")
    facts = inspect_md_run(md_run)
    assert facts['mode'] == 'single' and facts['mode_source'] == 'submit.sh parameters'
    assert facts['line_refs']['mode']['line'] == 2


def test_registered_run_inspection_adds_facts_without_following_foreign_spec(md_run, tmp_path, monkeypatch):
    from bimem_agent import result_inspector
    private = tmp_path / 'private-spec.json'; private.write_text('SYNTHETIC_OUTSIDE_SECRET')
    spec = md_run / 'spec.json'; spec.symlink_to(private)
    record = {'run_dir': str(md_run), 'result_path': str(md_run / 'md_result.json'), 'spec_path': str(spec)}
    monkeypatch.setattr(result_inspector, 'load_run', lambda *a, **k: record)
    result = result_inspector.inspect_run('owned-run')
    assert result['md_native']['solver_log']['final_minimization']['force_two_norm_final'] == 14.3778
    assert 'spec' not in result and result['inspection_errors']
    assert 'SYNTHETIC_OUTSIDE_SECRET' not in json.dumps(result)


def test_md_inspector_only_reads_exact_local_files_and_rejects_symlink_escape(md_run, tmp_path, monkeypatch):
    from bimem_agent.result_inspector import inspect_md_run
    outside = tmp_path / 'outside.log'; outside.write_text('SYNTHETIC_OUTSIDE_SECRET')
    (md_run / 'solver.log').unlink(); (md_run / 'solver.log').symlink_to(outside)
    seen = []
    original = Path.open
    def guarded(path, *a, **kw):
        if path.resolve() == outside:
            seen.append(path); pytest.fail('outside log must not be opened')
        return original(path, *a, **kw)
    monkeypatch.setattr(Path, 'open', guarded)
    facts = inspect_md_run(md_run)
    assert not facts['ok'] and not seen
    assert 'SYNTHETIC_OUTSIDE_SECRET' not in json.dumps(facts)


@pytest.mark.parametrize('blocker', [None, 'foreign_owner', 'different_workdir'])
def test_numeric_inspect_run_exposes_facts_only_for_owned_matching_md_receipt(md_run, monkeypatch, blocker):
    from agents import registry, job_watch
    from agents.watch_context import set_context
    record = {'job_id': '109107', 'tool': 'run_md_optimize', 'username': 'alice',
              'conv_id': 'md', 'work_dir': str(md_run)}
    if blocker == 'foreign_owner': record['username'] = 'bob'
    monkeypatch.setattr(job_watch, 'get_watch', lambda: SimpleNamespace(get=lambda _: record))
    monkeypatch.setattr(registry.slurm, 'check_job_status', lambda *a, **kw: {'state': 'COMPLETED'})
    set_context('alice', 'md', 'lead-orchestrator', '')
    params = {'run_id': '109107', 'work_dir': str(md_run.parent / 'different') if blocker == 'different_workdir' else str(md_run)}
    result = registry._exec_inspect_run(params)
    if blocker:
        assert result.get('blocked') and 'md_native' not in result
    else:
        assert result['md_native']['solver_log']['final_minimization']['force_two_norm_final'] == 14.3778


def test_owned_terminal_md_inspection_survives_scheduler_history_purge(md_run, monkeypatch):
    from agents import registry, job_watch
    from agents.watch_context import set_context
    record = {'job_id': '109107', 'tool': 'run_md_optimize', 'username': 'alice', 'conv_id': 'md',
              'work_dir': str(md_run), 'terminal': True, 'failed': False, 'state': 'COMPLETED'}
    monkeypatch.setattr(job_watch, 'get_watch', lambda: SimpleNamespace(get=lambda _: record))
    monkeypatch.setattr(registry.slurm, 'check_job_status', lambda *a, **k: pytest.fail('owned terminal receipt needs no scheduler query'))
    set_context('alice', 'md', 'lead-orchestrator', '')
    result = registry._exec_inspect_run({'run_id': '109107'})
    assert result['state'] == 'COMPLETED' and result['source'] == 'owned_job_watch_receipt'
    assert result['md_native']['solver_log']['final_minimization']['native_tolerance_stop'] is False


def _production_block(rows='72 299 1000\n76 297 1010\n80 296 980\n'):
    return f'''SEPPILOT_STAGE production begin
Setting up Verlet run ...
Unit style : real
Step Temp Volume
{rows}Loop time of 0.4 on 2 procs for 8 steps with 424 atoms
SEPPILOT_STAGE production end
'''


def test_md_inspection_separates_production_from_minimization_and_run_zero(md_run):
    from bimem_agent.result_inspector import inspect_md_run
    (md_run / 'md_result.json').write_text(json.dumps({'mode': 'md', 'success': True}))
    with (md_run / 'solver.log').open('a') as log:
        log.write(_production_block())
        log.write('Setting up Verlet run ...\nStep Temp Volume\n80 300 9999\nLoop time of 0 on 2 procs for 0 steps\n')
    facts = inspect_md_run(md_run)
    sampled = facts['production_thermo']
    assert sampled['source_sha256'] == facts['artifacts']['solver.log']['sha256']
    assert sampled['native_steps'] == 8 and sampled['native_mpi_tasks'] == 2
    assert sampled['sample_count'] == 3 and sampled['volume_change_percent'] == pytest.approx(-2)
    assert sampled['first']['values']['Temp'] == 299 and sampled['last']['values']['Volume'] == 980
    assert sampled['column_units']['Volume'] == 'angstrom^3'
    assert sampled['convergence'] == 'unknown' and sampled['scientific_acceptance'] is False
    assert sampled['first']['line'] < sampled['last']['line'] < sampled['loop_summary_line']


@pytest.mark.parametrize('case', ['missing_marker', 'duplicate', 'truncated', 'reset', 'nonfinite', 'zero_steps'])
def test_ambiguous_production_never_returns_an_endpoint_estimate(case):
    from agents.md_production import production_summary
    raw = _production_block()
    if case == 'missing_marker':
        raw = raw.split('SEPPILOT_STAGE production end')[0]
    elif case == 'duplicate':
        raw *= 2
    elif case == 'truncated':
        raw = raw.replace('80 296 980\n', '')
    elif case == 'reset':
        raw = raw.replace('76 297', '70 297')
    elif case == 'nonfinite':
        raw = raw.replace('296 980', '296 NaN')
    elif case == 'zero_steps':
        raw = raw.replace('8 steps', '0 steps')
    assert production_summary(raw.encode()) is None


def test_legacy_open_empty_md_artifacts_do_not_trigger_nfs_reader_open(tmp_path, monkeypatch):
    from bimem_agent import result_inspector
    for name in ('md_result.json', 'solver.log'):
        (tmp_path / name).touch()
    original = result_inspector.os.open

    def check(path, *args, **kwargs):
        if path in ('md_result.json', 'solver.log'):
            pytest.fail('attempted to open a live empty writer')
        return original(path, *args, **kwargs)

    monkeypatch.setattr(result_inspector.os, 'open', check)
    observed = result_inspector.inspect_md_run(tmp_path)
    assert not observed['ok'] and not observed['artifacts']


@pytest.mark.parametrize('mutation', ['none', 'failed', 'no_energy', 'no_production', 'wrong_steps',
                                      'wrong_mpi', 'foreign_receipt', 'missing_json', 'truncated_log'])
def test_adapter_counts_one_run_not_duplicated_thermo_and_stdout(md_run, tmp_path, mutation):
    candidate = node(md_run, 'md')
    candidate['contract']['arguments']['production_steps'] = 40 if mutation == 'wrong_steps' else 8
    candidate['resource_allocation'] = {'cpus': 4 if mutation == 'wrong_mpi' else 2}
    result = md_run / 'md_result.json'
    candidate['result']['result_json_path'] = str(tmp_path / 'elsewhere' if mutation == 'foreign_receipt' else result)
    summary = dict(mode='md', success=mutation != 'failed',
                   energy=None if mutation == 'no_energy' else 3.0,
                   thermo_history={'headers': ['Step', 'Temp', 'TotEng'], 'text': 'Loop time of 1'})
    if mutation == 'missing_json':
        result.unlink()
    else:
        result.write_text(json.dumps(summary))
    if mutation != 'no_production':
        with (md_run / 'solver.log').open('a') as log:
            log.write(_production_block().split('SEPPILOT_STAGE production end')[0]
                      if mutation == 'truncated_log' else _production_block())
    (md_run / 'thermo_history.json').write_text(json.dumps(summary['thermo_history']))
    (md_run / 'logs').mkdir()
    (md_run / 'logs/job.out').write_text(json.dumps(summary))
    (md_run / 'other.log').write_text('Step Temp TotEng\n0 298 123\nLoop time of 1 on 2 procs for 8 steps\n')
    dossier = build_validation_dossier(candidate, 'new-md', tmp_path / 'evidence')
    valid = mutation == 'none'
    assert dossier['verdict'] == ('pass' if valid else 'recover')
    assert dossier['counts'] == dict(attempted=1, succeeded=int(valid), failed=int(not valid))
    assert dossier['requires_agent_review']
    assert dossier['method_facts']['finite_energy_and_completion'] is valid


def test_legacy_md_log_does_not_treat_temperature_as_finite_energy():
    from agents.result_validation import _classify_md
    valid, facts, _ = _classify_md('Step Temp TotEng\n0 298 nan\nLoop time of 1 on 2 procs for 8 steps\n')
    assert not valid and not facts['finite_energy']


def test_md_dossier_identity_tracks_allocation_and_original_attempt_budget(md_run, tmp_path):
    candidate = node(md_run, 'md')
    candidate['resource_allocation'] = {'cpus': 2}
    candidate['result']['stage_budgets'] = {'production_steps': 8}
    (md_run / 'md_result.json').write_text('{"success":true,"mode":"md","energy":4}')
    with (md_run / 'solver.log').open('a') as log:
        log.write(_production_block())
    def validate():
        return build_validation_dossier(candidate, 'test-identity', tmp_path / 'evidence')
    good = validate()
    assert good['verdict'] == 'pass'
    candidate['resource_allocation']['cpus'] = 3
    wrong_ranks = validate()
    candidate['resource_allocation']['cpus'] = 2
    candidate['result']['stage_budgets']['production_steps'] = 20
    wrong_steps = validate()
    assert wrong_ranks['verdict'] == wrong_steps['verdict'] == 'recover'
    assert len({d['evidence_call_id'] for d in (good, wrong_ranks, wrong_steps)}) == 3


@pytest.mark.parametrize('mutation', ['none', 'mismatch', 'foreign', 'changed_log', 'symlink'])
def test_md_reader_source_is_bound_to_log_and_local_trajectory(md_run, mutation):
    from bimem_agent.result_inspector import inspect_md_run
    sidecar = md_run / 'thermo_history.json'
    sidecar.write_text('{"blocks":[]}')
    declared = {'path':str(sidecar), 'bytes':sidecar.stat().st_size,
                'sha256':hashlib.sha256(sidecar.read_bytes()).hexdigest()}
    history = {'artifact':declared, 'source_sha256':hashlib.sha256((md_run/'solver.log').read_bytes()).hexdigest()}
    if mutation == 'mismatch': declared['sha256'] = '0'*64
    if mutation == 'foreign': declared['path'] = '/tmp/foreign.json'
    if mutation == 'changed_log': history['source_sha256'] = '0'*64
    if mutation == 'symlink':
        sidecar.rename(md_run/'other.json')
        sidecar.symlink_to(md_run/'other.json')
    (md_run/'md_result.json').write_text(json.dumps(dict(mode='md',success=True,energy=2,thermo_history=history)))
    observed = inspect_md_run(md_run)
    assert ('thermo_history.json' in observed['artifacts']) == (mutation=='none')


@pytest.mark.parametrize('change', ['settles', 'unstable', 'bytes', 'inode', 'size'])
def test_md_first_open_may_refresh_timestamp_only_with_stable_identical_bytes(md_run, monkeypatch, change):
    import os
    from bimem_agent.result_inspector import _read_local_md_file

    name = 'md_result.json'
    path = md_run / name
    original = path.read_bytes()
    original_stat = os.stat
    count = 0

    def observe(file, *args, **kwargs):
        nonlocal count
        if file == name and kwargs.get('dir_fd') is not None:
            count += 1
            if count == 2:
                if change == 'bytes':
                    path.write_bytes(b' ' * len(original))
                elif change == 'size':
                    path.write_bytes(original + b' ')
                elif change == 'inode':
                    path.rename(md_run / 'previous.json')
                    path.write_bytes(original)
                else:
                    os.utime(path, (1, 1))
            if count == 3 and change == 'unstable':
                os.utime(path, (2, 2))
        return original_stat(file, *args, **kwargs)

    monkeypatch.setattr(os, 'stat', observe)
    if change == 'settles':
        raw, artifact = _read_local_md_file(md_run, name, 8192)
        assert raw == original and artifact['sha256'] == hashlib.sha256(original).hexdigest()
        assert count == 3
    else:
        with pytest.raises(ValueError, match='changed'):
            _read_local_md_file(md_run, name, 8192)


def test_md_dossier_recalls_shared_file_leases_before_sampling(md_run, tmp_path, monkeypatch):
    import os
    from agents import workload_budget
    real_open = os.open
    busy = {'md_result.json', 'solver.log'}
    observed = []

    def busy_once(file, flags, *extra, **options):
        if file in busy and flags & os.O_NONBLOCK:
            observed.append(file)
            busy.remove(file)
            raise BlockingIOError('NFS writer lease')
        return real_open(file, flags, *extra, **options)

    monkeypatch.setattr(workload_budget.os, 'open', busy_once)
    dossier = build_validation_dossier(node(md_run), 'nfs-test', tmp_path / 'evidence')
    assert set(observed) == {'md_result.json', 'solver.log'}
    assert dossier['verdict'] == 'pass' and dossier['method_facts']['md_native']['ok']


def test_production_extrema_are_from_sampled_rows_not_just_endpoints():
    from agents.md_production import production_summary
    evidence = production_summary(_production_block('72 299 1000\n76 201 1010\n80 296 980\n').encode())
    temp = evidence['sample_statistics']['Temp']
    assert temp['minimum'] == 201 and temp['minimum_step'] == 76 and temp['range'] == 98
    assert not temp['nondecreasing'] and not temp['nonincreasing']
    assert temp['minimum_line'] == evidence['first']['line'] + 1
    volume = evidence['sample_statistics']['Volume']
    assert volume['range'] == 30 and volume['maximum_step'] == 76
    assert not volume['nonincreasing'] and not volume['nondecreasing']
    assert not evidence['scientific_acceptance']


def test_md_direct_inspection_exposes_all_production_samples_without_extra_read(md_run):
    from bimem_agent.result_inspector import inspect_md_run
    (md_run / 'md_result.json').write_text(json.dumps({'mode':'md', 'success':True}))
    with (md_run/'solver.log').open('a') as log:
        log.write(_production_block())
    info = inspect_md_run(md_run)['production_thermo']
    assert info['production_samples']['values'] == [[72,299,1000],[76,297,1010],[80,296,980]]
    assert info['production_samples']['headers'] == ['Step','Temp','Volume']
    assert info['production_samples']['lines'][0] == info['first']['line']
    assert info['production_samples']['lines'][-1] == info['last']['line']
