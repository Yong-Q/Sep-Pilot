"""Short-run evidence is source-bound and never changes native acceptance."""
import copy
import hashlib
from pathlib import Path

import pytest

from agents.md_production import production_summary, review_md_samples


def log(rows=3):
    values = ''.join(f'{i} {300+i} {401-i}\n' for i in range(rows))
    return f'''SEPPILOT_STAGE production begin
Setting up Verlet run ...
Unit style : real
Step Temp Volume
{values}Loop time of 0.4 on 2 procs for {rows-1} steps with 424 atoms
SEPPILOT_STAGE production end
'''.encode()


def source(tmp_path, raw):
    work = tmp_path/'run'
    work.mkdir()
    p = work/'solver.log'
    p.write_bytes(raw)
    item = dict(path=str(p), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    facts = dict(md_native=dict(mode='md', production_thermo=production_summary(raw),
                  result_dir=str(work), artifacts={'solver.log':item}))
    node = dict(contract=dict(tool='run_md_optimize'), result=dict(work_dir=str(work)))
    return p, node, facts


@pytest.mark.parametrize('count', [2, 3, 13, 64, 65])
def test_review_preserves_original_dossier_and_all_or_no_rows(tmp_path, count):
    raw = log(count)
    p, node, facts = source(tmp_path, raw)
    frozen = copy.deepcopy(facts)
    proof = review_md_samples(tmp_path, node, facts)['md_native']['production_thermo']
    assert facts == frozen and 'production_samples' not in facts['md_native']['production_thermo']
    assert p.read_bytes() == raw
    assert proof['convergence'] == 'unknown' and proof['scientific_acceptance'] is False
    if count > 64:
        assert 'production_samples' not in proof
        return
    sample = proof['production_samples']
    assert sample['complete'] and sample['headers'] == ['Step','Temp','Volume']
    assert len(sample['lines']) == len(sample['values']) == len(sample['line_sha256']) == count
    for line, values, checksum in zip(sample['lines'],sample['values'],sample['line_sha256']):
        original = raw.splitlines()[line-1]
        assert values == list(map(float,original.split()))
        assert hashlib.sha256(original).hexdigest() == checksum


@pytest.mark.parametrize('mutation', ['changed_log', 'wrong_dir', 'path_escape', 'duplicate_stage',
    'missing', 'symlink', 'endpoint', 'count', 'source', 'unit', 'method', 'wrong_tool', 'size'])
def test_no_samples_from_invalid_or_replaced_sources(tmp_path, mutation):
    raw = log()
    p, node, facts = source(tmp_path, raw)
    md = facts['md_native']
    summary = md['production_thermo']
    if mutation=='changed_log':p.write_bytes(raw.replace(b'301',b'601'))
    if mutation=='wrong_dir':node['result']['work_dir'] = str(tmp_path)
    if mutation=='path_escape':md['artifacts']['solver.log']['path'] = str(tmp_path/'other')
    if mutation=='duplicate_stage':p.write_bytes(raw+raw)
    if mutation=='missing':p.rename(p.with_suffix('.old'))
    if mutation=='symlink':
        original = p.rename(p.with_suffix('.original'))
        p.symlink_to(original)
    if mutation=='endpoint':summary['first']['values']['Temp'] += 1
    if mutation=='count':summary['sample_count'] += 1
    if mutation=='source':summary['source_sha256'] = '0'*64
    if mutation=='unit':summary['column_units']['Temp'] = 'F'
    if mutation=='method':md['mode'] = 'single'
    if mutation=='wrong_tool':node['contract']['tool'] = 'read_file'
    if mutation=='size':md['artifacts']['solver.log']['bytes'] = 1
    assert review_md_samples(tmp_path,node,facts) is facts


def test_oversized_table_not_truncated():
    raw = log(64).decode().splitlines()
    raw[3] += ''.join(f' custom{i}' for i in range(25))
    for i in range(4,68):
        raw[i] += ' 1234567890123.5' * 25
    summary = production_summary(('\n'.join(raw)+'\n').encode(), include_samples=True)
    assert summary and summary['sample_count']==64 and 'production_samples' not in summary


@pytest.mark.parametrize('mutation', ['none', 'foreign', 'stale', 'job', 'incomplete', 'missing',
                                       'contract', 'path', 'invalid', 'active', 'failure'])
def test_placement_requires_actual_owned_terminal_job(tmp_path, monkeypatch, mutation):
    from types import SimpleNamespace
    from agents.md_production import completed_md_placement

    p, node, facts = source(tmp_path, log())
    node.update(job_ids=['41'], attempt_id='a', recovery_key='key', jobs_confirmed_terminal=True)
    node['result']['job_id'] = '41'
    item = dict(job_id='41', attempt_id='a', recovery_key='key', state='COMPLETED',
                terminal=True, failed=False, tool='run_md_optimize', node='node25',
                username=tmp_path.parent.name, conv_id=tmp_path.name, work_dir=str(p.parent))
    if mutation=='foreign':item['conv_id']='other'
    if mutation=='stale':item['attempt_id']='stale'
    if mutation=='job':item['job_id']='40'
    if mutation=='incomplete':item['terminal']=False
    if mutation=='contract':node['contract']['tool']='read_file'
    if mutation=='path':item['work_dir']=str(tmp_path)
    if mutation=='invalid':item['node']='../foreign'
    if mutation=='active':item['state']='RUNNING'
    if mutation=='failure':item['failed']=True
    if mutation=='missing':item=None
    monkeypatch.setattr('agents.job_watch.get_watch', lambda: SimpleNamespace(get=lambda k:item))
    reported = completed_md_placement(tmp_path, node, facts)
    if mutation=='none':
        assert reported['reported_node']=='node25' and reported['source']=='owned_terminal_job_watch'
    else:
        assert reported is None


@pytest.mark.parametrize('mutation', ['none','job','script','settings','mpi','cif','work','stage','changed','memory'])
def test_requested_resources_remain_distinct_from_observed_stages(tmp_path, monkeypatch, mutation):
    import json
    import shlex
    from types import SimpleNamespace
    from agents.md_production import md_delivery_context

    p, node, facts = source(tmp_path, log(9))
    work = p.parent
    node.update(job_ids=['41'], attempt_id='a', recovery_key='key', jobs_confirmed_terminal=True)
    node['result'].update(job_id='41',script=str(work/'submit.sh'))
    item = dict(job_id='41', attempt_id='a', recovery_key='key', state='COMPLETED',
                terminal=True, failed=False, tool='run_md_optimize', node='node25',
                username=tmp_path.parent.name, conv_id=tmp_path.name, work_dir=str(work))
    monkeypatch.setattr('agents.job_watch.get_watch', lambda: SimpleNamespace(get=lambda k:item))
    node['resource_allocation']=dict(cpus=2, memory_mb=4096, partition='compute', nodelist='node25')
    params=dict(mode='md', output_dir=str(work), force_field='UFF', temperature=299,
                pressure=1, cutoff=6, timestep=.5, warmup_steps=0, equilibration_steps=0,
                production_steps=8, cif_path=str(tmp_path/'X.cif'), n_procs=2)
    node['contract']['arguments']=dict(params)
    adapter=dict(success=True, work_dir=str(work),stage_budget_completed=True,cif_name='X',
                 stage_seconds={'solver': 1.5, 'interface': 28, 'conversion': -1, 'test': 2},
                 actual_steps=dict(warmup=0,equilibration=0,production=8,total=8))
    if mutation=='script':node['result']['script']=str(tmp_path/'other.sh')
    if mutation=='settings':params['temperature']=301
    if mutation=='mpi':params['n_procs']=16
    if mutation=='cif':params['cif_path']=str(tmp_path/'Y.cif')
    if mutation=='work':params['output_dir']=str(tmp_path/'other')
    if mutation=='stage':adapter['actual_steps']['production']=4
    if mutation=='memory':node['resource_allocation']['memory_mb']=2048
    if mutation=='job':item['job_id']='777'
    script = """#!/bin/bash
#SBATCH -p compute
#SBATCH -n 1
#SBATCH --cpus-per-task=2
#SBATCH --nodelist=node25
#SBATCH --mem=4096M
python /worker/md_runtime.py --publish-result --parameters """ + shlex.quote(json.dumps(params))
    for name, text in [('submit.sh',script),('md_result.json',json.dumps(adapter))]:
        target=work/name
        target.write_text(text)
        facts['md_native']['artifacts'][name] = dict(path=str(target),bytes=len(text),sha256=hashlib.sha256(text.encode()).hexdigest())
    if mutation=='changed':(work/'submit.sh').write_text(script.replace('4096M','8192M'))
    result=md_delivery_context(tmp_path,node,facts)
    if mutation=='job':
        assert result is None
    elif mutation=='none':
        assert result['submitted_resources']['memory_mb']==4096
        assert result['submitted_parameters']['cif_path']==params['cif_path']
        assert result['actual_steps']['equilibration']==0
        assert result['adapter_stage_seconds'] == {'solver': 1.5, 'interface': 28}
    else:
        assert result['reported_node']=='node25'
        assert 'submitted_parameters' not in result
