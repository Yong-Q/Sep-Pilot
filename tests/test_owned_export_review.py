"""Link displayed exports to their verified producer without replaying the work."""
from copy import deepcopy

from agents.answer_delivery import completed_notification_binding, digest, draft_identity
from agents.lifecycle import native_progress_receipt
from agents.parallel_workflow import WorkflowStore
from agents.scientific_review import native_result_sources, referenced_native_steps
from tests.test_sandbox_recipe import factory, finished


def test_display_aliases_link_exact_current_export_and_detect_tamper(finished):
    root, state = finished
    evidence = root / 'evidence'
    artifact = root / 'summary/artifacts/summary.json'
    for display in ('summary/artifacts/summary.json', '.../summary/artifacts/summary.json',
                    '…/summary/artifacts/summary.json', './summary/artifacts/summary.json',
                    'summary.json'):
        answer = f'下载 `{display}`。'
        assert referenced_native_steps(state, evidence, answer) == ['summarize']
        source, = native_result_sources(state, evidence, answer)
        assert source['artifact_observations'][0]['path'] == str(artifact)
        assert source['scientific_acceptance'] is False
    for bad in ('../summary/artifacts/summary.json', 'other/summary/artifacts/summary.json',
                '/elsewhere/summary/artifacts/summary.json', 'summary/artifacts/summary.json.old',
                'private/summary.json', 'no files here'):
        assert not referenced_native_steps(state, evidence, f'`{bad}`')
    other = deepcopy(state)
    other['nodes']['second'] = deepcopy(other['nodes']['summarize'])
    other['nodes']['second']['contract']['expected_outputs'] = [str(root / 'other/summary.json')]
    assert not referenced_native_steps(other, evidence, '`summary.json`')
    assert referenced_native_steps(other, evidence, '`summary/artifacts/summary.json`') == ['summarize']
    artifact.write_text('{}')
    assert referenced_native_steps(state, evidence, '`summary.json`') == ['summarize']
    assert not native_result_sources(state, evidence, '`summary.json`')


def test_export_activation_only_receipts_and_exact_worker_delivery(finished):
    root, state = finished
    node = state['nodes']['summarize']
    wid = WorkflowStore.identity(state['username'], state['conv_id'])
    version = state['plan_version']
    start = dict(kind='workflow_started', supervisor='pending',
                 event_id=f'runtime:{wid}:start:{version}', payload=dict(runtime_id=wid, plan_version=version))
    patch = dict(kind='plan_patch_applied', supervisor='pending', event_id='initial',
                 payload=dict(main_already_handling=True, initial_user_authorized=True, patch=dict(new_version=version)))
    for event in (start, patch):
        assert native_progress_receipt(event, state)['status'] == 'notification_only'
        assert not native_progress_receipt(event, dict(state, user_paused=True))
        for field in ('failure_recovery', 'requires_user', 'error'):
            assert not native_progress_receipt(dict(event, payload=dict(event['payload'], **{field: True})), state)
        for status in ('failed', 'uncertain', 'pending'):
            assert not native_progress_receipt(event, dict(state, nodes={'summarize':dict(node, status=status)}))
    assert not native_progress_receipt(dict(start, event_id='other'), state)
    event = dict(kind='worker_completed', supervisor='pending',
                 event_id=f"runtime:{wid}:{node['token']}:succeeded",
                 payload=dict(runtime_id=wid, plan_version=version, runtime_completed=True, step_id='summarize',
                              correlation_token=node['token'], origin_goal_version=node['origin_goal_version'],
                              result_ref=node['result_ref'], evidence_call=node['evidence_call']))
    assert not native_progress_receipt(event, state)
    sources = native_result_sources(state, root / 'evidence', '`summary.json`')
    binding = dict(step_id='summarize', token=node['token'])
    review = dict(payload=dict(native_result_sources=sources, native_bindings=[binding], runtime_completed=True))
    delivery = draft_identity(state['username'], state['conv_id'], 'turn', state['goal_contract'], 'Done', review)
    delivery.update(phase='published', review_status='verified', publication_id=delivery['draft_id'],
                    review_receipt_sha256=digest({'verified':True}))
    assert completed_notification_binding(event, state, delivery,
                                          goal_sha256=digest(state['goal_contract'])) == binding
