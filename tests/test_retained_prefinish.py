import copy
import pytest

from agents.parallel_workflow import _current_or_retained_dossier


def fixture():
    contract = dict(
        step_id="run",
        agent="analyst",
        tool="run_pore_analysis",
        arguments={"n_samples": 1500},
        depends_on=[],
        expected_outputs=["a.csv"],
    )
    saved = dict(
        plan_version=1,
        evidence_call_id="proof",
        verdict="pass",
        method_facts={"value": 1},
        inventory={},
    )
    node = dict(
        contract=contract,
        status="prefinish",
        token="one",
        attempt_id="first",
        execution_plan_version=1,
        job_ids=["41"],
        jobs_confirmed_terminal=True,
        validation_dossier=saved,
    )
    state = dict(
        plan_version=1,
        goal_contract=dict(
            approved_nodes=[contract],
            approved_plan_version=1,
            execution_authorized=True,
        ),
        nodes={"run": node},
    )
    state["plan_history"] = [copy.deepcopy(state)]
    state["plan_version"] = 2
    state["goal_contract"]["approved_plan_version"] = 2
    return state, node, dict(copy.deepcopy(saved), inventory={"full": True})


def test_exact_retained_receipt_survives_downstream_edit():
    state, node, dossier = fixture()
    assert _current_or_retained_dossier(state, "run", node, dossier)


@pytest.mark.parametrize(
    "mutation",
    [
        "attempt",
        "job",
        "gap",
        "science",
        "token",
        "paused",
        "approval",
        "data",
        "terminal",
    ],
)
def test_retained_receipt_never_approves_changed_evidence(mutation):
    state, node, dossier = fixture()
    if mutation == "attempt":
        node["attempt_id"] = "other"
    if mutation == "token":
        node["token"] = "other"
    if mutation == "job":
        node["job_ids"] = ["49"]
    if mutation == "gap":
        state["plan_history"] = []
    if mutation == "science":
        node["contract"]["arguments"]["n_samples"] = 2000
    if mutation == "paused":
        state["user_paused"] = True
    if mutation == "approval":
        state["goal_contract"]["execution_authorized"] = False
    if mutation == "data":
        dossier["method_facts"]["value"] = 100
    if mutation == "terminal":
        node["jobs_confirmed_terminal"] = False
    assert not _current_or_retained_dossier(state, "run", node, dossier)


@pytest.mark.parametrize("change", ["none", "owner", "step", "checksum", "stale", "raw", "outcome"])
def test_pore_inspection_binds_the_exact_read_and_its_raw_files(tmp_path, monkeypatch, change):
    import hashlib
    import json
    from agents import scientific_review
    from agents.parallel_workflow import _verified_pore_read
    state, node, _ = fixture()
    observed = dict(read_only=True, no_resubmission=True, step_id='run',
                    evidence_call_id='proof', status='inspected', node_status='prefinish',
                    job_ids=['41'],method_facts={'pore_native': {'completed':2}})
    call=dict(tool='inspect_workflow_result',call_id='one',failed=False,time=42,
              params={'step_id':'run'},result=json.dumps(observed))
    record=dict(call,evidence_path=str(tmp_path/'one.json'),result_sha256=hashlib.sha256(call['result'].encode()).hexdigest())
    source=dict(call_id='proof',method_facts=observed['method_facts'])
    if change=='owner':record['evidence_path']=str(tmp_path/'other/one.json')
    if change=='step':call['params']={'step_id':'other'}
    if change=='checksum':record['result_sha256']='0'*64
    if change=='stale':node['attempt_id']='changed'
    if change=='raw':source['method_facts']={'pore_native':{'completed':1}}
    if change=='outcome':call['failed']=True
    monkeypatch.setattr(scientific_review,'native_result_sources',lambda *a,**kw:[source])
    assert _verified_pore_read(state,'run',node,call,[record],tmp_path) == (change=='none')


@pytest.mark.parametrize('change', ['none','job','token','attempt','contract','history','receipt','review'])
def test_retention_when_job_finishes_between_two_downstream_edits(change):
    state, current, dossier = fixture()
    first = state['plan_history'][0]['nodes']['run']
    first['status'] = 'waiting_jobs'
    first.pop('validation_dossier')
    first['jobs_confirmed_terminal'] = False
    current['validation_dossier']['plan_version'] = dossier['plan_version'] = 2
    mid = copy.deepcopy(state)
    state['plan_history'].append(mid)
    state['plan_version'] = state['goal_contract']['approved_plan_version'] = 3
    if change=='job':first['job_ids']=['55']
    if change=='token':first['token']='different'
    if change=='attempt':first['attempt_id']='different'
    if change=='contract':first['contract']['arguments']['n_samples']=10
    if change=='history':state['plan_history'].pop(0)
    if change=='receipt':first['validation_dossier']=dossier
    if change=='review':mid['nodes']['run']['validation_dossier']['verdict']='fail'
    assert _current_or_retained_dossier(state,'run',current,dossier) == (change=='none')
