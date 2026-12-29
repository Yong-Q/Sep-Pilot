"""A job-level ExitCode must come from this exact completed scheduler receipt."""
from types import SimpleNamespace
import pytest

from agents import job_progress, slurm
from agents.scientific_review import _with_terminal_observations

def observed(monkeypatch,tmp_path,report):
    def query(cmd, **kwargs):
        value = report if cmd[0]=='scontrol' else ''
        return SimpleNamespace(returncode=0,stdout=value,stderr='')
    monkeypatch.setattr(slurm.subprocess,'run',query)
    monkeypatch.setattr(slurm,'get_config',lambda:SimpleNamespace(project_root=tmp_path))
    return slurm.check_job_status('42')


def bound(monkeypatch, tmp_path, status):
    root=tmp_path/'alice'/'session'
    work=str(root/'attempt')
    job=dict(username='alice', conv_id='session', job_id='42', work_dir=work, state='COMPLETED',
             tool='run_cdft', scheduler_host='', attempt_id='attempt',recovery_key='recovery',
             terminal=True, failed=False)
    node=dict(contract={'tool':'run_cdft'}, attempt_id='attempt', recovery_key='recovery',
              job_ids=['42'], result=dict(job_id='42',work_dir=work), jobs_confirmed_terminal=True)
    monkeypatch.setattr('agents.job_watch.get_watch',lambda:SimpleNamespace(get=lambda job_id:job))
    job_progress.observe(job,status,{},10)
    def read():
        source=dict(step_id='run',attempt_id='attempt',job_ids=['42'])
        return _with_terminal_observations(root,{'nodes':{'run':node}},[source])[0].get('scheduler_observation')
    return read,job,node


@pytest.mark.parametrize('code',['0:0','17:0','0:9'])
def test_current_terminal_record_preserved_verbatim(monkeypatch,tmp_path,code):
    status=observed(monkeypatch,tmp_path,'JobId=42 JobState=COMPLETED ExitCode='+code)
    read,job,node=bound(monkeypatch,tmp_path,status)
    assert read()['exit_code']==code
    assert read()['job_id']=='42' and read()['source']=='scontrol'
    job_progress.observe(job,dict(status='COMPLETED',terminal=True),{},20)
    assert not read()


@pytest.mark.parametrize('report',[
    'JobId=42 JobState=COMPLETED', 'JobId=42 JobState=RUNNING ExitCode=0:0',
    'JobId=41 JobState=COMPLETED ExitCode=0:0', 'JobId=42 JobState=COMPLETED ExitCode=reported',
    'JobId=42 JobState=COMPLETED ExitCode=0:0 ExitCode=7:0',
    'JobId=42 JobState=COMPLETED DerivedExitCode=0:0',
    'JobId=42 JobState=COMPLETED ExitCode=0:0\nJobId=43 JobState=COMPLETED ExitCode=0:0',
    'JobState=COMPLETED ExitCode=0:0','JobId=42 JobState=UNKNOWN ExitCode=0:0'])
def test_ambiguous_or_missing_exit_not_inferred(monkeypatch,tmp_path,report):
    status=observed(monkeypatch,tmp_path,report)
    read,_,_=bound(monkeypatch,tmp_path,status)
    assert not read()


@pytest.mark.parametrize('field,value',[
    ('attempt_id','other'),('conv_id','other'),('username','other'),('recovery_key','changed'),
    ('tool','run_gcmc_batch'),('work_dir','different'),('scheduler_host','other'),
    ('terminal',False),('failed',True),('job_id','99'),('state','CANCELLED')])
def test_attempt_and_ownership_are_rechecked(monkeypatch,tmp_path,field,value):
    status=observed(monkeypatch,tmp_path,'JobId=42 JobState=COMPLETED ExitCode=0:0')
    read,job,_=bound(monkeypatch,tmp_path,status)
    assert read()
    job[field]=value
    assert not read()
