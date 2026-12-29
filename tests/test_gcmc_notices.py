"""Only suppress exact, already-delivered local work from the same approved batch."""
import copy
import hashlib
import json
import pytest

from agents.answer_delivery import completed_notification_binding, covered_completion_notices, digest
from tests.test_native_reader_completion import reader_flow


def _sha(data):
    return hashlib.sha256(data.encode()).hexdigest()


def _attach(node, name):
    ref = {'call_id':name, 'evidence_path':f'/owned/evidence/{name}.json'}
    call = dict(ref, failed=False, tool=node['contract']['tool'], params=node['contract']['arguments'],
                result_sha256=_sha(json.dumps(node['result'],ensure_ascii=False)))
    node.update(result_ref=ref, evidence_call=call)


@pytest.fixture
def chain(reader_flow):
    event, state, draft = reader_flow
    producer, reader = (state['nodes'][s] for s in ('compute','reader'))
    output = reader['result']['path']
    original = 'material,q\r\nA,0.4\r\n'
    writer = '/owned/evidence/export.json'
    paths = dict(draft['sources'])
    paths.update({output:_sha(original), output+'.md':_sha('markdown'),writer:_sha('receipt')})
    obs = {name:dict(path=name,size=5,sha256=_sha(name)) for name in ('data','native_input')}
    native = dict(root='/owned/batch', cases=[obs],all_cases_passed=True)
    paths.update({k:v['sha256'] for k,v in obs.items()})
    producer['contract']['tool']='run_gcmc_batch'
    producer['contract']['arguments']={'cycles':1000}
    producer['validation_dossier'].update(contract=copy.deepcopy(producer['contract']),
        method_facts={'gcmc_native': native})
    producer.update(result=dict(work_dir=native['root'],job_id='42'))
    _attach(producer,'batch')
    params=dict(work_dir=native['root'],output_csv=output,output_markdown=output+'.md')
    result=dict(ok=True,synthetic_data_used=False,output_csv=output,output_markdown=output+'.md',
        source_facts={k:dict(bytes=v['size'],sha256=v['sha256'])for k,v in obs.items()},
        output_facts={path:dict(sha256=paths[path]) for path in (output,output+'.md')})
    export=dict(status='succeeded',phase='finish',token='export',origin_goal_version=3,execution_plan_version=2,
        tool_returned=True,artifacts={path:{}for path in result['output_facts']},result=result,
        contract=dict(tool='analyze_gcmc_screening',arguments=params,depends_on=['compute']))
    state['nodes']['export']=export
    _attach(export,'export')
    reader['contract']['depends_on']=['export']
    reader['result'].update(content='material,q\nA,0.4',total_lines=2,limit=2)
    _attach(reader,'reader')
    event['payload'].update(result_ref=copy.deepcopy(reader['result_ref']),evidence_call=copy.deepcopy(reader['evidence_call']))
    event['supervisor_receipt']=dict(next_action='verified_complete',scientific_review={'passed':True},
                                     suggested_changes=[dict(step_id='reader',action='Summarize this same verified table')])
    state['goal_contract']['approved_nodes']=[dict(copy.deepcopy(n['contract']),step_id=k)for k,n in state['nodes'].items()]
    draft.update(goal_sha256=digest(state['goal_contract']),sources=list(paths.items()))
    draft['native_bindings'].extend([dict(step_id='export',token='export'),copy.deepcopy(draft['native_bindings'][0])])
    draft['covered_notices']=covered_completion_notices([event],state,draft)
    return event,state,draft


def _match(chain):
    event,state,draft=chain
    return completed_notification_binding(event,state,draft,goal_sha256=digest(state['goal_contract']))


def test_same_batch_and_crlf_reader_covered(chain):
    assert _match(chain)


@pytest.mark.parametrize('change', ['goal','scope','job','attempt','hash','input','result','reader',
                                    'partial','conflict','unapproved','outside','action','review','token'])
def test_changed_batch_or_review_is_never_suppressed(chain,change):
    assert _match(chain)
    event,state,draft=chain
    nodes=state['nodes']
    if change=='goal': state['goal_contract']['version']+=1
    if change=='scope': state['conv_id']='foreign'
    if change=='job': nodes['compute']['job_ids']=['43']
    if change=='attempt': nodes['compute']['attempt_id']='new'
    if change=='hash': draft['sources']=[(k,'0'*64 if k=='data'else v)for k,v in draft['sources']]
    if change=='input': nodes['compute']['contract']['arguments']['cycles']=2000
    if change=='result': nodes['export']['result']['source_facts']['data']['sha256']='x'
    if change=='reader': nodes['reader']['result']['content']='material,q\nA,0.5'
    if change=='partial': nodes['reader']['result']['truncated']=True
    if change=='conflict': draft['native_bindings'][-1]['attempt_id']='different'
    if change=='unapproved': state['goal_contract']['approved_nodes'].pop()
    if change=='outside': event['supervisor_receipt']['suggested_changes'][0]['step_id']='another'
    if change=='action': event['supervisor_receipt']['suggested_changes'][0]['action']='new advice'
    if change=='review': event['supervisor_receipt']['scientific_review']['passed']=False
    if change=='token': nodes['export']['token']='new'
    assert not _match(chain)


@pytest.fixture
def final_reader(chain):
    event, state, draft = chain
    producer = state['nodes']['compute']
    producer['result']['script'] = '/owned/batch/submit.sh'
    _attach(producer,'batch')
    draft['sources'].extend([(producer['result']['script'],_sha('submission')),
                             (producer['result_ref']['evidence_path'],_sha('batch receipt'))])
    event.update(main_chat='pending', supervisor='delivered')
    event['payload']['runtime_completed'] = True
    decision = dict(next_action='verified_complete', reason='all nodes and native evidence complete',
                    suggested_changes=[dict(step_id='compute', action='Report observed CPU request'),
                                       dict(action='Include the verified CSV in the answer')],
                    evidence_refs=[node['evidence_call']['call_id'] for node in state['nodes'].values()])
    facts = dict(jobs=[dict(job_id='42',state='COMPLETED',terminal=True,failed=False)],
                 runtime_status='completed',failed_recovery_keys=[],unresolved_recovery_keys=[],
                 active_runtime_nodes=[])
    event['supervisor_receipt'] = dict(**copy.deepcopy(decision), authoritative_facts=facts,
        evidence_calls=[dict(tool='supervisor_decision',agent='supervisor',params=decision,
                             call_id='verified-read',failed=False)])
    draft['covered_notices'] = covered_completion_notices([event],state,draft)
    return chain


def test_reviewed_reader_with_final_job_and_bound_advice(final_reader):
    assert _match(final_reader)
    event, state, draft = final_reader
    event['supervisor_receipt']['reason'] = 'different decision'
    event['supervisor_receipt']['evidence_calls'][0]['params']['reason'] = 'different decision'
    assert not _match(final_reader)


@pytest.mark.parametrize('bad', [
    'missing_job', 'pending', 'partial_refs', 'new_job', 'awaiting_review', 'error', 'repair',
    'wrong_call', 'new_node', 'new_scope', 'requires_user', 'another_author', 'source', 'script',
    'observer_failed', 'failed_recovery', 'new_suggestion', 'unverified_answer', 'waiting_user',
    'incomplete_dag', 'handoff', 'pause', 'source_gap', 'retry_job', 'observer_error'])
def test_do_not_swallow_nonfinal_or_unbound_advice(final_reader,bad):
    assert _match(final_reader)
    event, state, draft = final_reader
    receipt = event['supervisor_receipt']
    facts = receipt['authoritative_facts']
    decision = receipt['evidence_calls'][0]
    if bad == 'missing_job': facts['jobs'].clear()
    if bad == 'pending': facts['jobs'][0]['state'] = 'PENDING'
    if bad == 'partial_refs': receipt['evidence_refs'].pop()
    if bad == 'new_job': facts['jobs'][0]['job_id']='43'
    if bad == 'awaiting_review': event['supervisor']='processing'
    if bad == 'error': event['payload']['error']='read failed'
    if bad == 'repair': receipt['next_action']='diagnose_and_fix'
    if bad == 'wrong_call': decision['params']['reason']='unrelated'
    if bad == 'new_node': receipt['suggested_changes'][0]['step_id']='other'
    if bad == 'new_scope': receipt['suggested_changes'][0]['changes']=[]
    if bad == 'requires_user': receipt['requires_user']=True
    if bad == 'another_author': decision['agent']='analyst'
    if bad == 'source': draft['sources'].pop()
    if bad == 'script': draft['sources'].pop(-2)
    if bad == 'observer_failed': decision['failed']=True
    if bad == 'failed_recovery': facts['failed_recovery_keys']=['issue']
    if bad == 'new_suggestion': receipt['suggested_changes'][0]['action']='Check new results'
    if bad == 'unverified_answer': draft['review_status']='insufficient_evidence'
    if bad == 'waiting_user': event['main_chat']='waiting_user'
    if bad == 'incomplete_dag': event['payload']['runtime_completed']=False
    if bad == 'handoff': receipt['next_action']='propose_plan_patch'
    if bad == 'pause': state['user_paused']=True
    if bad == 'source_gap': draft['source_gaps']=['missing']
    if bad == 'retry_job': facts['unresolved_recovery_keys']=['uncertain']
    if bad == 'observer_error': receipt['observer_error']='evidence inaccessible'
    draft['covered_notices'] = covered_completion_notices([event],state,draft)
    assert not _match(final_reader)


@pytest.mark.parametrize('case', ['verified','unknown_source','unresolved_issue','changed_tool','failed_read','changed_owner'])
def test_supplementary_supervisor_readbacks_require_already_verified_sources(final_reader, case):
    event,state,draft = final_reader
    receipt = event['supervisor_receipt']
    decision, = receipt['evidence_calls']
    review = dict(passed=True, issues=[])
    if case=='unresolved_issue':
        review['issues'].append('Correct the derived quantities')
    decision['params']['scientific_review'] = review
    receipt['scientific_review'] = copy.deepcopy(review)
    check = dict(tool='read_file', agent='supervisor', failed=False, call_id='read-same-csv',
                 params={'path':state['nodes']['reader']['result']['path']})
    if case=='unknown_source': check['params']['path']='/unexpected.csv'
    if case=='changed_tool': check['tool']='run_bash'
    if case=='failed_read': check['failed']=True
    if case=='changed_owner': check['agent']='other'
    receipt['evidence_calls'].insert(0,check)
    draft['covered_notices'] = covered_completion_notices([event],state,draft)
    assert bool(_match(final_reader)) == (case=='verified')
