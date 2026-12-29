"""A local export's late notification can match an already published, verified answer."""
import copy
from pathlib import Path

import pytest

from agents.answer_delivery import completed_notification_binding, digest, draft_identity, sources_unchanged
from agents.scientific_review import native_result_sources
from tests.test_sandbox_recipe import factory, finished


def _delivery(root, state):
    export = root / "summary/artifacts/summary.json"
    source, = native_result_sources(state, root / "evidence", str(export))
    node = state["nodes"]["summarize"]
    binding = dict(step_id="summarize", token=node["token"], attempt_id=None, job_ids=[], dossier_call_id=None)
    review = dict(payload=dict(native_result_sources=[source], native_bindings=[binding],
                               runtime_completed=True, required_evidence_families=["native_results"]))
    delivery = draft_identity(state["username"], state["conv_id"], "turn", state["goal_contract"],
                              "Exported results", review)
    delivery.update(phase="published", review_status="verified", publication_id=delivery["draft_id"],
                    review_receipt_sha256=digest({"verified": True}))
    from agents.parallel_workflow import WorkflowStore
    workflow = WorkflowStore.identity(state["username"], state["conv_id"])
    event = dict(kind="worker_completed", event_id=f"runtime:{workflow}:{node['token']}:succeeded", payload=dict(
        step_id="summarize", runtime_id=workflow,
        runtime_completed=True, plan_version=state["plan_version"], origin_goal_version=node["origin_goal_version"],
        correlation_token=node["token"], attempt_id=None, result_ref=node["result_ref"],
        evidence_call=node["evidence_call"]))
    return event, delivery


def _match(event, state, delivery):
    return completed_notification_binding(event, state, delivery, goal_sha256=digest(state["goal_contract"]))


@pytest.mark.parametrize("finished", ["clean", "corrected-clean"], indirect=True)
def test_repeated_completion_matches_only_a_verified_local_delivery(finished):
    root, state = finished
    event, delivery = _delivery(root, state)
    assert sources_unchanged(delivery["sources"])
    assert _match(event, state, delivery) == delivery["native_bindings"][0]
    for key, value in [("phase", "limited"), ("review_status", "insufficient_evidence"),
                       ("source_gaps", ["missing"]), ("review_receipt_sha256", None),
                       ("publication_id", "different"), ("username", "other"), ("goal_sha256", "other")]:
        assert _match(event, state, dict(delivery, **{key: value})) is None
    for index in range(len(delivery["sources"])):
        changed = copy.deepcopy(delivery)
        changed["sources"].pop(index)
        assert _match(event, state, changed) is None
    for key, value in [("requires_user", True), ("step_id", "other"), ("runtime_id", "other"),
                       ("origin_goal_version", 3), ("attempt_id", "job"), ("correlation_token", "old"),
                       ("plan_version", 8), ("runtime_completed", False), ("result_ref", {}),
                       ("evidence_call", {})]:
        notice = dict(event, payload=dict(event["payload"], **{key: value}))
        assert _match(notice, state, delivery) is None
    assert _match(dict(event, kind="job_completed"), state, delivery) is None
    assert _match(dict(event, event_id="other"), state, delivery) is None
    for key, value in (("token", "other"), ("attempt_id", "job"), ("status", "prefinish"),
                       ("phase", "unsettled"), ("job_ids", ["123"])):
        changed = copy.deepcopy(state)
        changed["nodes"]["summarize"][key] = value
        assert _match(event, changed, delivery) is None
    rejected = dict(event, supervisor_receipt={"scientific_review": {"passed": False}})
    assert _match(rejected, state, delivery) is None

    for key, value in [("producer", {}), ("script_sha256", "0" * 64), ("execution_id", "other"),
                       ("owner", {}), ("inputs", []), ("artifacts", []), ("ok", False)]:
        changed = copy.deepcopy(state)
        changed["nodes"]["summarize"]["result"][key] = value
        assert _match(event, changed, delivery) is None

    # The API performs this filesystem check between its two pure binding checks.
    path = Path(state["nodes"]["summarize"]["result"]["correction_attempt_output_dir"]) / "script.py"
    path.write_text("pass")
    assert not sources_unchanged(delivery["sources"])


def test_existing_job_binding_remains_available_for_non_sandbox_jobs():
    binding = dict(step_id="compute", token="tok", attempt_id="attempt", job_ids=["19"], dossier_call_id="id")
    node = dict(binding, status="succeeded", node_verification={"owner": "analyst"},
                validation_dossier={"evidence_call_id": "id"})
    runtime = dict(status="completed", username="u", conv_id="c", nodes={"compute": node}, goal_contract={})
    delivery = dict(phase="published", review_status="verified", runtime_completed=True,
                    sources=[("native", "digest")], native_bindings=[binding],
                    username="u", conv_id="c", goal_sha256=digest({}))
    event = dict(kind="worker_completed", payload=dict(step_id="compute", correlation_token="tok",
                                                       attempt_id="attempt"))
    assert _match(event, runtime, delivery) == binding
    node["node_verification"] = None
    assert _match(event, runtime, delivery) is None


@pytest.mark.parametrize('finished', ['corrected-clean'], indirect=True)
def test_verified_report_covers_only_exact_queued_notices(finished):
    from agents.answer_delivery import covered_completion_notices
    root, state = finished
    event, delivery = _delivery(root, state)
    event['payload']['runtime_completed'] = False
    parent = f"runtime:{event['payload']['runtime_id']}:start:{state['plan_version']}"
    waiting = {'kind': 'supervisor_review', 'event_id': parent + ':review',
               'payload': {'parent_event_id': parent, 'supervisor_decision': {'next_action': 'wait_existing'}}}
    delivery['covered_notices'] = covered_completion_notices([event, waiting], state, delivery)
    assert len(delivery['covered_notices']) == 2
    for notice in (event, waiting):
        assert _match(notice, state, delivery)
        assert not _match(notice, state, dict(delivery, phase='limited'))
        assert not _match(notice, state, dict(delivery, review_status='pending'))
        changed = copy.deepcopy(notice)
        changed['payload']['requires_user'] = True
        assert not _match(changed, state, delivery)
        changed = copy.deepcopy(notice)
        changed['payload']['error'] = 'new failure'
        assert not _match(changed, state, delivery)
    assert not _match(event, dict(state, user_paused=True), delivery)
    assert not _match(waiting, dict(state, plan_version=state['plan_version'] + 1), delivery)


@pytest.mark.parametrize("finished", ["clean"], indirect=True)
def test_only_exact_completed_export_reminders_can_be_acknowledged(finished):
    root, state = finished
    event, delivered = _delivery(root, state)
    producer = state['nodes']['summarize']
    decision = dict(next_action='verified_complete',
                    evidence_refs=[event['event_id'], producer['result_ref']['call_id']],
                    suggested_changes=[dict(step_id='summarize', action='deliver final results')],
                    authoritative_facts=dict(jobs=[], active_runtime_nodes=[], failed_recovery_keys=[],
                                             unresolved_recovery_keys=[], runtime_status='completed'))
    reminder = dict(kind='supervisor_review', main_chat='pending', supervisor='delivered',
                    event_id=event['event_id']+':review', supervisor_receipt=decision,
                    payload=dict(event['payload'], parent_event_id=event['event_id'],
                                 workflow_id=state['conv_id'],supervisor_decision=decision))
    assert not _match(reminder, state, delivered)
    producer['result']['table_checks'] = [{'ok': True}]
    # Only exercise notice classification here. The sandbox digest itself
    # is verified in the preceding positive and mutation tests.
    from agents.export_completion import delivered_export_notice
    from unittest.mock import patch
    producer['contract']['depends_on'] = ['calc']
    state['nodes']['calc'] = dict(status='succeeded', token='native', attempt_id='a',
        contract=dict(tool='run_pore_analysis'), job_ids=['43'], jobs_confirmed_terminal=True,
        result_ref={'call_id':'calc-proof'}, validation_dossier=dict(verdict='pass',evidence_call_id='proof'))
    delivered['native_bindings'].append(dict(step_id='calc', token='native', attempt_id='a',
                                             job_ids=['43'], dossier_call_id='proof'))
    decision['evidence_refs'].append('calc-proof')
    decision['authoritative_facts']['jobs']=[dict(job_id='43',state='COMPLETED',terminal=True,failed=False)]
    with patch('agents.answer_delivery._delivered_sandbox',return_value=True):
        assert delivered_export_notice(reminder, state, delivered)
        assert _match(reminder, state, delivered)
        decision['evidence_refs'].remove(event['event_id'])
        assert _match(reminder, state, delivered)
        missing = copy.deepcopy(reminder)
        missing['supervisor_receipt']['evidence_refs'].remove('calc-proof')
        assert not _match(missing, state, delivered)
        for mutation in ('pause','control','job','stale','failure','review','action','target','input','owner'):
            changed, current, receipt = copy.deepcopy((reminder, state, delivered))
            item = changed['supervisor_receipt']
            if mutation == 'pause':current['user_paused']=True
            if mutation == 'control':changed['payload']['requires_user']=True
            if mutation == 'job':item['authoritative_facts']['jobs'][0]['job_id']='wrong'
            if mutation == 'stale':changed['payload']['plan_version']+=1
            if mutation == 'failure':item['authoritative_facts']['failed_recovery_keys']=['x']
            if mutation == 'review':item['scientific_review']={'passed':False}
            if mutation == 'action':item['next_action']='repair'
            if mutation == 'target':item['suggested_changes'][0]['step_id']='calc'
            if mutation == 'input':current['nodes']['calc']['token']='other'
            if mutation == 'owner':changed['payload']['workflow_id']='other'
            assert not _match(changed,current,receipt),mutation
