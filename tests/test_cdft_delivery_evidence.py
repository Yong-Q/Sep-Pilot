"""Read-only cDFT delivery joins only owned, authentic facts and explicit comparisons."""
import copy

import pytest

from agents import job_watch
from agents.answer_delivery import source_references, sources_unchanged
from agents.cdft_delivery_evidence import _framework
from agents.scientific_review import cdft_delivery_source, native_result_sources
from tests.test_cdft_partial_recovery import partial_cdft
from tests.test_cdft_result_facts import fixture
from tests.test_cdft_workflow_result_inspection import complete_inspected_cdft
from tests.test_parallel_workflow import factory


CIF = b"""data_test
_cell_length_a 84
_cell_length_b 32
_cell_length_c 32
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_Int_Tables_number 1
loop_
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
C 0 0 0
"""


@pytest.mark.parametrize('change', ['none','positions','charge','parameters','symmetry','malformed'])
def test_framework_comparison_never_assumes_the_declared_model(tmp_path,change):
    _,work,_=fixture(tmp_path)
    dat=(work/'input/a.dat').read_bytes()
    raw=CIF
    if change=='positions':
        raw=raw.replace(b'C 0 0 0',b'C 0 0.5 0')
    if change=='symmetry':
        raw=raw.replace(b'number 1', b'number 2')
    if change=='malformed':
        raw=raw.replace(b'C 0 0 0', b'C 0 0')
    if change=='charge':
        dat=dat.replace(b'3 50 0',b'3 50 -0.2')
    ref={'C':(3.,51. if change=='parameters' else 50.)}
    if change in ('symmetry','malformed'):
        with pytest.raises(ValueError):
            _framework(raw,dat,ref)
        return
    result=_framework(raw,dat,ref)
    assert result['listed_sites']==1
    assert result['coordinates_and_cell_match']==(change!='positions')
    assert result['framework_UFF_sigma_epsilon_match']==(change!='parameters')
    assert result['maximum_absolute_framework_charge_e']==(0.2 if change=='charge' else 0.)


def test_answer_evidence_attaches_approved_request_without_mutating_native_facts(partial_cdft, monkeypatch):
    rt,work,calls,call=complete_inspected_cdft(partial_cdft)
    rt.finish_node('cdft',[call['call_id']],'Finite native outputs only, optimization status unknown.')
    monkeypatch.setattr(job_watch,'get_watch',lambda:rt.job_watch)
    state=rt.snapshot()
    before=copy.deepcopy(state)
    node=state['nodes']['cdft']
    source,=native_result_sources(state,rt.root/'evidence',selected_steps={'cdft'})
    assert source['controller_evidence']['job_id']=='42'
    assert source['controller_evidence']['preparation']['status']=='not_bound'
    assert source['method_facts']==node['validation_dossier']['method_facts']
    verified=cdft_delivery_source(source,node,rt.root)
    references=source_references({'payload':{'native_result_sources':[verified]}})
    assert sources_unchanged(references)
    assert state==before and len(calls)==1
    original=rt.job_watch.get
    monkeypatch.setattr(rt.job_watch,'get',lambda job:{**original(job),'username':'foreign'})
    rejected,=native_result_sources(state,rt.root/'evidence',selected_steps={'cdft'})
    assert rejected['controller_evidence']=={'status':'unverified'}
    assert rejected['method_facts']==source['method_facts']
    (work/'cdft_job.sh').write_text('changed script')
    assert not sources_unchanged(references)


def test_cpu_job_directives_are_requests_not_allocation_proof():
    from agents.cdft_delivery_evidence import _batch_request
    data = (b'#!/bin/bash\n#SBATCH -p gpu\n#SBATCH -w gpu2\n#SBATCH --nodes=1\n#SBATCH --ntasks=1\n'
            b'#SBATCH --cpus-per-task=2\n#SBATCH --mem=4096M\n#SBATCH -t 00:30:00\n')
    resources=dict(nodelist='gpu2',partition='gpu',memory_mb=4096,num_processes=2,walltime='00:30:00')
    facts=_batch_request(data,resources)
    assert facts['matches_submission_receipt'] and not facts['explicit_GPU_directive']
    assert not _batch_request(data,dict(resources,memory_mb=2048))['matches_submission_receipt']
    for extra in (b'#SBATCH --gpus=1',b'#SBATCH --gres=gpu:1',b'#SBATCH --mem=8G'):
        assert _batch_request(data+extra,resources)=={'status':'unrecognized_directives'}
