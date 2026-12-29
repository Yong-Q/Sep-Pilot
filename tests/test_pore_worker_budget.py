"""Capture dispatch and native shell concurrency with an inert xargs fixture."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import pytest
from agents.watch_context import set_context, clear_context


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1]/'tools/zeopp.py'
    spec = importlib.util.spec_from_file_location('pore_budget_under_test', path)
    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    monkeypatch.setattr(module, 'find_zeopp', lambda: '/inert/not-executed-zeo')
    inputs = tmp_path/'cifs';inputs.mkdir()
    for i in range(8): (inputs/f'{i}.cif').write_text('fixture only')
    requests = []
    monkeypatch.setattr('agents.slurm.submit_and_return', lambda **kw: requests.append(kw) or {'submitted': False})
    clear_context()
    yield module, inputs, requests
    clear_context()


def execute_inert_command(tmp_path, command, slurm_cpus):
    fixtures = tmp_path/'bin';fixtures.mkdir()
    executable = fixtures/'xargs'
    executable.write_text('#!/usr/bin/env python3\nimport os,json,sys\njson.dump({"args":sys.argv[1:],"threads":{k:os.environ.get(k) for k in ["OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"]}},open(os.environ["CAPTURE_FILE"],"w"))\n')
    executable.chmod(0o755)
    record = tmp_path/'capture.json'
    env = {**os.environ, 'PATH': str(fixtures)+os.pathsep+os.environ['PATH'], 'CAPTURE_FILE': str(record),
           'SLURM_CPUS_PER_TASK': str(slurm_cpus), 'SLURM_JOB_ID': 'fixture-not-a-job'}
    result = subprocess.run(['bash', '-c', command], capture_output=True, text=True, env=env, timeout=10)
    assert result.returncode == 0, result.stderr
    return json.loads(record.read_text())


@pytest.mark.parametrize('reviewed,expected', [(None,4),(1,1),(2,2),(4,4)])
def test_batch_workers_and_requested_cpu_share_review_budget(prepared, tmp_path, reviewed, expected):
    module, inputs, requests = prepared
    if reviewed is not None: set_context(resource_allocation={'resource_review_id':'proof','cpus':reviewed})
    module.submit_pore_analysis(cif_dir=str(inputs), work_dir=str(tmp_path/'work'))
    request = requests[0]
    assert request['cpus_per_task'] == expected
    captured = execute_inert_command(tmp_path, request['command'], expected)
    args = captured['args']
    assert int(args[args.index('-P')+1]) == expected
    assert set(captured['threads'].values()) == {'1'}


def test_job_environment_caps_a_larger_prepared_worker_budget(prepared, tmp_path):
    module, inputs, requests = prepared
    set_context(resource_allocation={'resource_review_id':'proof','cpus':4})
    module.submit_pore_analysis(cif_dir=str(inputs), work_dir=str(tmp_path/'work'))
    captured = execute_inert_command(tmp_path, requests[0]['command'], 1)
    args = captured['args']
    assert int(args[args.index('-P')+1]) == 1


@pytest.mark.parametrize('invalid', [0,-1,True,'4'])
def test_invalid_parallelism_cannot_reach_submission(prepared, tmp_path, invalid):
    module, inputs, requests = prepared
    with pytest.raises(ValueError):
        module.submit_pore_analysis(cif_dir=str(inputs), work_dir=str(tmp_path/'work'), n_threads=invalid)
    assert not requests


def test_two_worker_attempts_cannot_read_each_others_raw_output(prepared, tmp_path, monkeypatch):
    module, inputs, requests = prepared
    monkeypatch.setattr('agents.workspace.session_dir', lambda kind:tmp_path/kind)
    for step,attempt in [('one','a'),('two','a'),('one','b')]:
        set_context(username='bench',conv_id='session',step_id=step,attempt_id=attempt)
        module.submit_pore_analysis(cif_dir=str(inputs),output_csv=str(tmp_path/(step+'.csv')))
    work = [Path(req['work_dir'])for req in requests]
    assert len(set(work))==3 and all(f.parent==tmp_path/'pore'for f in work)
    assert all((f/'output').is_dir() for f in work)


def test_zeo_output_is_explicit_and_per_step(tmp_path):
    from agents.workflow_patch import complete_compute_contract as complete
    root = tmp_path/'runs/u/c'
    raw={'tool':'run_pore_analysis','expected_outputs':[],'arguments':{'cif_path':'a.cif'}}
    a,b=[complete(raw,n,tmp_path,root) for n in ('one','two')]
    assert a['expected_outputs']==[a['arguments']['output_csv']]
    assert a['expected_outputs']!=b['expected_outputs']
    assert Path(a['expected_outputs'][0]).is_relative_to(root)
    assert complete(a,'one',tmp_path,root)==a
    assert 'output_csv' not in raw['arguments']
    path=str(root/'chosen.csv')
    c=complete(dict(raw,expected_outputs=[path]),'one',tmp_path,root)
    assert c['arguments']['output_csv']==path and c['expected_outputs']==[path]


def test_diameter_only_does_not_sample_or_impute_missing_properties(prepared,tmp_path,monkeypatch):
    from agents.pore_facts import inspect_pore
    module,inputs,requests=prepared
    fake=tmp_path/'stub'
    fake.write_text("""#!/bin/bash
set -eu
[[ "$1" == -ha && "$2" == -res && $# == 3 ]] || exit 9
printf 'a.res 5.12345 2.34567 3.4\\n' > "${3%.cif}.res"
""")
    fake.chmod(0o700)
    monkeypatch.setattr(module,'find_zeopp',lambda:str(fake))
    work=tmp_path/'work'
    module.submit_pore_analysis(cif_dir=str(inputs),work_dir=str(work),properties='diameters')
    script=requests[0]['command']
    assert ' -volpo ' not in script and ' -sa ' not in script
    subprocess.run(['bash','-c',script],env={**os.environ,'SLURM_JOB_ID':'42'},check=True,timeout=10)
    args=dict(properties='diameters',output_csv=str(work/'pore_results.csv'))
    report=inspect_pore(tmp_path,work,args,dict(args,work_dir=str(work),n_mofs=8))
    assert report['completed']==8 and report['n_samples'] is None and len(report['raw_sources'])==8
    records = module.read_csv(args['output_csv'])
    assert len(records) == 8 and all(x.df == 2.34567 and x.gsa is None for x in records)
    assert set(report['rows'][0])=={'cif_name','di_A','df_A','dif_A'}
    with pytest.raises(ValueError,match='selection'):
        inspect_pore(tmp_path,work,args,dict(args,properties='all',work_dir=str(work),n_mofs=8))


@pytest.mark.parametrize('diameters', [False, True])
def test_zeo_dispatch_confirms_conditions_and_rejects_changed_script(prepared, tmp_path, monkeypatch, diameters):
    from agents.pore_facts import _dispatch_evidence
    from agents.slurm import render_sbatch_script

    module, inputs, _ = prepared
    work = tmp_path/'work'
    def submit(**kwargs):
        script = work/'submit.sh'
        script.write_text(render_sbatch_script(**kwargs))
        return dict(submitted=True, job_id='72', script=str(script))
    monkeypatch.setattr('agents.slurm.submit_and_return', submit)
    args = dict(probe_radius=1.4, n_samples=3000, properties='diameters' if diameters else 'all')
    result = module.submit_pore_analysis(cif_dir=str(inputs), work_dir=str(work), **args)
    (work/'job.done').write_text('72\n')
    def inspect():
        return _dispatch_evidence(tmp_path, work, args, result, diameters)['dispatch']
    facts = inspect()
    assert facts['high_accuracy'] and facts.get('channel_radius_A') == (None if diameters else 1.4)
    if not diameters:
        with pytest.raises(ValueError, match='conditions'):
            _dispatch_evidence(tmp_path, work, dict(args, probe_radius=1.3), result, diameters)
    (work/'job.done').write_text('73\n')
    with pytest.raises(ValueError, match='marker'):
        inspect()
    (work/'job.done').write_text('72\n')
    script = work/'submit.sh'
    script.write_text(script.read_text().replace('-ha ', ''))
    with pytest.raises(ValueError, match='changed'):
        inspect()
