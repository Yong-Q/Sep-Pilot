"""Answer delivery identity and bounded source checks; no execution authority."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat

POLICY_VERSION = 1


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,default=str).encode()).hexdigest()


def source_references(event):
    payload=event.get('payload',{})
    values=payload.get('source_inputs',[])+payload.get('native_result_sources',[])
    references=set();stack=list(values);visited=0
    while stack:
        value=stack.pop();visited+=1
        if visited>8192 or len(references)>144:
            return [('', 'source summary exceeds bounded verification limit')]
        if isinstance(value,dict):
            if isinstance(value.get('path'),str) and isinstance(value.get('sha256'),str):
                references.add((value['path'],value['sha256']))
            stack.extend(item for item in value.values() if isinstance(item,(dict,list)))
        elif isinstance(value,list):
            stack.extend(value)
    return sorted(references)


def sources_unchanged(references, max_bytes=64*1024*1024):
    """Hash exact cited source bytes, bounded across all files, never follow links."""
    remaining=max_bytes
    if len(references)>144: return False
    for name,expected in references:
        path=Path(name)
        try:
            if not path.is_absolute() or path.resolve(strict=True)!=path: return False
            from .workload_budget import open_observation
            fd=open_observation(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
            try:
                before=os.fstat(fd)
                if not stat.S_ISREG(before.st_mode) or not 0<before.st_size<=remaining: return False
                checksum=hashlib.sha256();size=0
                while size<=before.st_size:
                    part=os.read(fd,min(65536,before.st_size+1-size))
                    if not part: break
                    checksum.update(part);size+=len(part)
                after=os.fstat(fd);visible=os.stat(path,follow_symlinks=False)
                identity=lambda v:(v.st_dev,v.st_ino,v.st_size,v.st_mtime_ns,v.st_ctime_ns)
                if size!=before.st_size or identity(before)!=identity(after) or identity(after)!=identity(visible): return False
                if checksum.hexdigest()!=expected: return False
                remaining-=size
            finally: os.close(fd)
        except (OSError,ValueError,TypeError): return False
    return True


def source_link_identities(references, max_bytes=64*1024*1024):
    """Supplement an actual SHA check across later bounded status I/O.

    This is neither a hash proof nor a cache/permission for any mutation.
    Callers must still perform sources_unchanged inside the identity interval.
    """
    if len(references)>144:return None
    identities=[];remaining=max_bytes
    try:
        for name,expected in references:
            path=Path(name)
            if not path.is_absolute() or path.resolve(strict=True)!=path:return None
            from .workload_budget import open_observation
            fd=open_observation(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
            try:
                info=os.fstat(fd);visible=os.stat(path,follow_symlinks=False)
                identity=lambda value:(value.st_dev,value.st_ino,value.st_size,value.st_mtime_ns,value.st_ctime_ns)
                if (not stat.S_ISREG(info.st_mode) or not 0<info.st_size<=remaining
                        or identity(info)!=identity(visible)):return None
                identities.append((name,expected,identity(info)));remaining-=info.st_size
            finally:os.close(fd)
    except (OSError,ValueError,TypeError):return None
    return tuple(identities)


def draft_identity(username,conv_id,uid,goal,text,event):
    core={'policy_version':POLICY_VERSION,'username':username,'conv_id':conv_id,'turn_uid':uid,
          'goal_sha256':digest(goal),'text_sha256':hashlib.sha256(text.encode()).hexdigest(),
          'sources':source_references(event),'source_gaps':event.get('payload',{}).get('source_gaps',[]),'native_bindings':event.get('payload',{}).get('native_bindings',[]),
          'workflow_status_sha256':(event.get('payload',{}).get('workflow_status')or {}).get('status_sha256'),
          'runtime_completed':event.get('payload',{}).get('runtime_completed') is True,'required_families':event.get('payload',{}).get('required_evidence_families',[])}
    return {**core,'draft_id':digest(core)}


def persist_draft(evidence_root,draft,text,event):
    """Immutable recovery evidence; caller persists its small context pointer."""
    if evidence_root is None: return None
    root=Path(evidence_root)
    if root.resolve(strict=True)!=root.absolute(): raise ValueError('unowned answer evidence root')
    path=root/('answer-draft-'+draft['draft_id']+'.json')
    raw=json.dumps({'draft':draft,'text':text,'review_event':event},sort_keys=True,ensure_ascii=False).encode()
    if len(raw)>4*1024*1024: raise ValueError('answer draft exceeds bounded evidence size')
    try: fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    except FileExistsError:
        from .workload_budget import open_observation
        fd=open_observation(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
        try:
            info=os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= 4*1024*1024:
                raise ValueError('invalid immutable answer draft')
            old=json.loads(os.read(fd,info.st_size+1))
            if old.get('draft') != json.loads(json.dumps(draft)) or old.get('text') != text:
                raise ValueError('immutable answer draft identity mismatch')
        finally: os.close(fd)
    else:
        with os.fdopen(fd,'wb') as stream:
            stream.write(raw);stream.flush();os.fsync(stream.fileno())
    return str(path)


def limited_answer(event,reason):
    """Do not leak rejected prose or invent a replacement scientific conclusion."""
    lines=['已有证据与产物已保留；本次答复的科学解释未完成证据核验，不能作为已验证结论。',
           '核验限制：'+str(reason)[:800]]
    for item in event.get('payload',{}).get('native_result_sources',[])[:16]:
        jobs=', '.join(str(v) for v in item.get('job_ids',[]))
        lines.append(f"已有结果证据：{item['path']}"+(f'；作业 {jobs}' if jobs else ''))
    lines.append('未重新计算或提交作业；可继续核对这些已有产物。')
    return '\n'.join(lines)


def _delivered_sandbox(event, runtime, delivery, binding, node):
    """Match the exact local producer. The API rehashes every source before acknowledgement."""
    from .parallel_workflow import WorkflowStore

    payload = event["payload"]
    step = binding["step_id"]
    token = binding["token"]
    owner = {key: runtime[key] for key in ("username", "conv_id")}
    workflow = WorkflowStore.identity(**owner)
    if (delivery["phase"] != "published" or delivery["review_status"] != "verified"
            or not delivery.get("publication_id") or delivery["publication_id"] != delivery["draft_id"]
            or delivery.get("source_gaps") or not delivery.get("review_receipt_sha256")
            or not token or token != node["token"] or payload["correlation_token"] != token
            or payload["runtime_id"] != workflow or payload["runtime_completed"] is not True
            or event["event_id"] != f"runtime:{workflow}:{token}:succeeded"
            or payload["plan_version"] != runtime["plan_version"]
            or runtime["goal_contract"]["approved_plan_version"] != runtime["plan_version"]
            or digest(runtime["goal_contract"]) != delivery["goal_sha256"]
            or payload["origin_goal_version"] != node["origin_goal_version"]
            or node["status"] != "succeeded" or node["phase"] != "finish"
            or node["tool_returned"] is not True or node.get("recovery_key")
            or any(item.get("attempt_id") or item.get("job_ids") for item in (node, binding, payload))
            or payload.get("error") or runtime.get("user_paused")):
        return False

    ref = node["result_ref"]
    call = node["evidence_call"]
    result = node["result"]
    if (payload["result_ref"] != ref or payload["evidence_call"] != call
            or call["call_id"] != ref["call_id"] or call["evidence_path"] != ref["evidence_path"]
            or call["failed"] is not False or call["tool"] != "run_analysis_sandbox"
            or call["params"] != (node.get("effective_arguments") or node["contract"]["arguments"])
            or result["producer"] != {"step_id": step, "runtime_token": token}
            or result["owner"] != owner or result["ok"] is not True
            or result["scientific_acceptance"] is not False or result["sandbox"]["os_isolated"] is not True
            or result["exit_code"] != 0 or result["status"] != "data_ready_needs_review"
            or not result["inputs"] or not result["artifacts"]):
        return False

    # Reconstruct only the producer's native serialization. Different or legacy
    # encodings fall back to ordinary delivery rather than guessing equivalence.
    raw = json.dumps(result, ensure_ascii=False, default=str)
    if hashlib.sha256(raw.encode()).hexdigest() != call["result_sha256"]:
        return False
    producer = {key: call[key] for key in ("call_id", "time", "agent", "tool", "params", "result_preview")}
    producer.update(result=raw, result_sha256=call["result_sha256"], failed=False)
    checksum = hashlib.sha256(json.dumps(producer, ensure_ascii=False, default=str).encode()).hexdigest()
    script = Path(result["correction_attempt_output_dir"]) / "script.py"
    required = {(ref["evidence_path"], checksum), (str(script), result["script_sha256"])}
    required.update((item["source_path"], item["sha256"]) for item in result["inputs"])
    required.update((item["path"], item["sha256"]) for item in result["artifacts"])
    return required.issubset({tuple(item) for item in delivery["sources"]})


def _native_reader_notices(events, runtime, delivery, workflow):
    """Deduplicate queued read-only receipts with exact reviewed producer sources.

    An unchanged answer must already cover each reader byte-for-byte. The
    dispatch path separately rehashes these files before recording delivery.
    """
    nodes = runtime['nodes']
    version = runtime['plan_version']
    goal = runtime['goal_contract']
    if (version != goal['approved_plan_version'] or not goal.get('version')
            or (delivery['username'], delivery['conv_id']) != (runtime['username'], runtime['conv_id'])):
        return {}
    sources = dict(delivery['sources'])
    if len(sources) != len(delivery['sources']):
        return {}
    producers = set()
    bindings = {}
    for binding in delivery['native_bindings']:
        step = binding['step_id']
        node = nodes[step]
        if step in bindings:
            if binding != bindings[step]:
                return {}
            continue
        bindings[step] = binding
        if node['contract'].get('tool') == 'analyze_gcmc_screening':
            continue
        dossier = node['validation_dossier']
        if (step in producers or node['phase'] != 'finish' or node['tool_returned'] is not True
                or node['jobs_confirmed_terminal'] is not True or not node['job_ids']
                or not binding['token'] or node['token'] != binding['token']
                or not binding['attempt_id'] or node['attempt_id'] != binding['attempt_id']
                or node['job_ids'] != binding['job_ids'] or node['job_ids'] != dossier['job_ids']
                or node['attempt_id'] != dossier['attempt_id'] or step != dossier['step_id']
                or dossier['workflow_id'] != workflow or dossier['plan_version'] != version
                or node['execution_plan_version'] != version or node['origin_goal_version'] != goal['version']
                or dossier['contract'] != node['contract'] or dossier['evidence_path'] not in sources
                or not binding['dossier_call_id'] or binding['dossier_call_id'] != dossier['evidence_call_id']
                or binding['dossier_call_id'] not in node['node_verification']['evidence_call_ids']):
            return {}
        producers.add(step)
    gcmc_exports = len(bindings) > len(producers)
    if gcmc_exports:
        from .gcmc_notices import completed_reader_reminder, linked_exports
        readers = linked_exports(nodes, producers, bindings, sources, goal)
    else:
        readers = {}
        for step, node in nodes.items():
            if step in producers:
                continue
            contract = node['contract']
            if contract['tool'] != 'read_file' or len(contract['depends_on']) != 1:
                return {}
            parent = contract['depends_on'][0]
            path = contract['arguments']['path']
            call, ref, result = node['evidence_call'], node['result_ref'], node['result']
            if (parent not in producers or path not in nodes[parent]['artifacts'] or path not in sources
                    or node['phase'] != 'finish' or node['tool_returned'] is not True or not node['token']
                    or node['execution_plan_version'] != version or node['origin_goal_version'] != goal['version']
                    or node.get('job_ids') or node.get('attempt_id') or node.get('artifacts')
                    or call['failed'] is not False or call['tool'] != 'read_file'
                    or call['params'] != contract['arguments'] or call['call_id'] != ref['call_id']
                    or call['evidence_path'] != ref['evidence_path'] or result['path'] != path
                    or result.get('error') or result['truncated'] is not False or result['offset'] != 0
                    or hashlib.sha256(result['content'].encode()).hexdigest() != sources[path]
                    or hashlib.sha256(json.dumps(result, ensure_ascii=False, default=str).encode()).hexdigest()
                       != call['result_sha256']):
                return {}
            readers[step] = node
    covered = {}
    for event in events:
        payload = event.get('payload') or {}
        step = payload.get('step_id')
        if event.get('kind') != 'worker_completed' or step not in readers:
            continue
        node = readers[step]
        receipt = event.get('supervisor_receipt') or {}
        # Only an explicitly passing, already completed GCMC review can
        # contain reminders about these same, now delivered reader results.
        # Include the entire receipt in the proof to detect later changes.
        suggestions = receipt.get('suggested_changes')
        reviewed_reminder = (
            gcmc_exports and receipt.get('next_action') == 'verified_complete'
            and (receipt.get('scientific_review') or {}).get('passed') is True
            and not receipt['scientific_review'].get('issues')
            and not receipt.get('observer_error') and not receipt.get('audit_pending')
            and isinstance(suggestions, list) and 0 < len(suggestions) <= len(readers)
            and all(isinstance(row, dict) and set(row) == {'step_id', 'action'}
                    and row['step_id'] in readers and isinstance(row['action'], str)
                    and readers[row['step_id']]['contract']['tool'] == 'read_file'
                    for row in suggestions))
        if gcmc_exports and suggestions and not reviewed_reminder:
            reviewed_reminder = completed_reader_reminder(event, nodes, producers, readers, sources)
        if (payload.get('requires_user') or payload.get('error') or payload.get('failure_recovery')
                or payload.get('attempt_id') or payload.get('job_ids') or payload.get('suggested_changes')
                or receipt.get('requires_user') or (suggestions and not reviewed_reminder)
                or receipt.get('next_action') not in (None, 'verified_complete')
                or (receipt.get('scientific_review') or {}).get('passed') is False
                or event.get('main_chat') in ('waiting_user', 'obsolete', 'processing')
                or event.get('supervisor') in ('waiting_user', 'obsolete', 'processing')
                or event.get('event_id') != f"runtime:{workflow}:{node['token']}:succeeded"
                or payload.get('runtime_id') != workflow or payload.get('workflow_id') != runtime['conv_id']
                or payload.get('plan_version') != version or payload.get('origin_goal_version') != goal['version']
                or payload.get('correlation_token') != node['token'] or payload.get('result_ref') != node['result_ref']
                or payload.get('evidence_call') != node['evidence_call']):
            continue
        proof = [event['kind'], payload, receipt] if gcmc_exports else [event['kind'], payload]
        covered[event['event_id']] = digest(proof)
    return covered


def covered_completion_notices(events, runtime, delivery):
    """Bind only already queued, successful notifications to a completed draft."""
    from .parallel_workflow import WorkflowStore
    if (runtime.get('status') != 'completed' or not delivery.get('runtime_completed')
            or runtime.get('user_paused') or not delivery.get('native_bindings')
            or delivery.get('source_gaps') or not delivery.get('sources')
            or digest(runtime.get('goal_contract')) != delivery.get('goal_sha256')):
        return {}
    version = runtime.get('plan_version')
    workflow = WorkflowStore.identity(runtime['username'], runtime['conv_id'])
    bound = {b['step_id']: b.get('token') for b in delivery['native_bindings']}
    nodes = runtime.get('nodes') or {}
    if not nodes or any(n.get('status') != 'succeeded' for n in nodes.values()):
        return {}
    if any((nodes.get(step) or {}).get('job_ids') for step in bound):
        try:
            return _native_reader_notices(events, runtime, delivery, workflow)
        except (KeyError, TypeError, ValueError, AttributeError, RecursionError):
            return {}
    # Every producer and numeric receipt must be bound. Remaining readers
    # may only consume an artifact already covered by the delivery.
    paths = {path for path, _ in delivery['sources']}
    for key, node in nodes.items():
        contract = node.get('contract') or {}
        if key in bound:
            if not bound[key] or bound[key] != node.get('token'):
                return {}
            if contract.get('tool') == 'compare_paired_metrics':
                if (node.get('phase') != 'finish' or node.get('job_ids') or node.get('attempt_id')
                        or node.get('tool_returned') is not True
                        or (node.get('result_ref') or {}).get('evidence_path') not in paths
                        or contract.get('arguments', {}).get('data_csv') not in paths):
                    return {}
            elif contract.get('tool') != 'run_analysis_sandbox':
                return {}
        elif (contract.get('tool') not in {'read_file', 'read_scientific_document'}
              or not contract.get('depends_on') or not set(contract['depends_on']) <= bound.keys()
              or contract.get('arguments', {}).get('path') not in paths):
            return {}
    covered = {}
    for event in events:
        payload = event.get('payload') or {}
        if payload.get('requires_user') or payload.get('error') or payload.get('failure_recovery'):
            continue
        if event.get('kind') == 'worker_completed':
            key = payload.get('step_id')
            node = nodes.get(key, {})
            if (not node.get('token') or node['token'] != payload.get('correlation_token')
                    or payload.get('runtime_id') != workflow or payload.get('plan_version') != version
                    or payload.get('result_ref') != node.get('result_ref')
                    or payload.get('evidence_call') != node.get('evidence_call')):
                continue
        elif event.get('kind') == 'supervisor_review':
            decision = payload.get('supervisor_decision') or {}
            parent = payload.get('parent_event_id')
            started = parent == f'runtime:{workflow}:start:{version}'
            applied = (payload.get('initial_user_authorized') is True
                       and payload.get('main_already_handling') is True
                       and payload.get('workflow_id') == runtime.get('conv_id')
                       and (payload.get('patch') or {}).get('new_version') == version
                       and digest(payload.get('goal_contract')) == delivery.get('goal_sha256'))
            waiting = started and decision.get('next_action') == 'wait_existing' and not decision.get('scientific_review')
            verified = ((started or applied) and decision.get('next_action') == 'verified_complete'
                        and not decision.get('suggested_changes')
                        and (decision.get('scientific_review') or {}).get('passed') is True)
            if verified and (not isinstance(parent, str) or event.get('event_id') != parent + ':review'):
                continue
            if not (waiting or verified):
                continue
        else:
            continue
        covered[event['event_id']] = digest([event['kind'], payload])
    return covered


def completed_notification_binding(event, runtime, delivery, *, goal_sha256):
    """An already delivered exact native attempt needs no new model turn."""
    if (event.get('kind') not in {'worker_completed','job_completed','supervisor_review'} or runtime.get('status')!='completed'
            or delivery.get('phase') not in {'published','limited'}
            or delivery.get('review_status') not in {'verified','insufficient_evidence'}
            or delivery.get('runtime_completed') is not True or not delivery.get('sources')
            or delivery.get('goal_sha256')!=goal_sha256
            or (delivery.get('username'),delivery.get('conv_id'))!=(runtime.get('username'),runtime.get('conv_id'))):return None
    payload=event.get('payload') or {};receipt=event.get('supervisor_receipt') or {}
    if payload.get('requires_user') or receipt.get('scientific_review',{}).get('passed') is False:return None
    if event.get('kind') in {'worker_completed','supervisor_review'}:
        from .md_notices import delivered_md_notice
        try:
            if delivered_md_notice(event, runtime, delivery):
                return {'event_id': event['event_id'], 'plan_version': runtime['plan_version']}
        except (KeyError, ValueError, TypeError, AttributeError, IndexError, RecursionError):
            pass
    covered = delivery.get('covered_notices') or {}
    if (event.get('event_id') in covered and covered.get(event['event_id'])
            and delivery.get('phase') == 'published'
            and delivery.get('review_status') == 'verified' and delivery.get('review_receipt_sha256')
            and delivery.get('publication_id') == delivery.get('draft_id')
            and covered_completion_notices([event], runtime, delivery).get(event['event_id'])
                == covered[event['event_id']]):
        return {'event_id': event['event_id'], 'plan_version': runtime['plan_version']}
    if event.get('kind') == 'supervisor_review':
        from .export_completion import delivered_export_notice
        try:
            if delivered_export_notice(event, runtime, delivery):
                return {'event_id': event['event_id'], 'plan_version': runtime['plan_version']}
        except (KeyError, AttributeError, TypeError, ValueError, RecursionError):
            pass
        return None
    for binding in delivery.get('native_bindings') or []:
        node=runtime.get('nodes',{}).get(binding.get('step_id'),{})
        if node.get('contract', {}).get('tool') == 'run_analysis_sandbox':
            if event['kind'] == 'worker_completed' and payload.get('step_id') == binding.get('step_id'):
                try:
                    if _delivered_sandbox(event, runtime, delivery, binding, node):
                        return binding
                except (KeyError, TypeError, ValueError, AttributeError, RecursionError):
                    return None
            continue
        if (node.get('status')!='succeeded' or not node.get('node_verification')
                or not binding.get('token') or binding.get('token')!=node.get('token')
                or not binding.get('attempt_id') or binding['attempt_id']!=node.get('attempt_id')
                or sorted(map(str,binding.get('job_ids',[])))!=sorted(map(str,node.get('job_ids',[])))
                or binding.get('dossier_call_id')!=node.get('validation_dossier',{}).get('evidence_call_id')):continue
        if event['kind']=='worker_completed':
            if (payload.get('step_id')!=binding['step_id'] or payload.get('correlation_token')!=binding['token']
                    or payload.get('attempt_id')!=binding['attempt_id']):continue
        else:
            job=payload.get('job') or {}
            if (str(job.get('job_id')) not in set(map(str,binding['job_ids']))
                    or job.get('attempt_id')!=binding['attempt_id'] or job.get('terminal') is not True
                    or job.get('failed') is not False or (job.get('username'),job.get('conv_id'))!=(runtime['username'],runtime['conv_id'])):continue
        return binding
    return None


def review_needs_recovery(record):
    if not isinstance(record, dict):
        return False
    pair = record.get('phase'), record.get('review_status')
    return pair == ('verifying', 'pending') or (
        pair == ('obsolete', 'cancelled') and str(record.get('turn_uid')).startswith('lifecycle:'))


def interrupted_review(session, username, conv_id, uid):
    """Return an interrupted draft only for the same completed workflow and turn."""
    record = session.context.get('answer_delivery') or {}
    if (not review_needs_recovery(record)
            or not uid or record.get('turn_uid') != uid
            or record.get('username') != username or record.get('conv_id') != conv_id
            or record.get('runtime_completed') is not True or not record.get('native_bindings')
            or record.get('source_gaps') or not record.get('sources')
            or getattr(session, '_active_answer_delivery_id', None)
            or getattr(session, '_pending_user_interaction', None)
            or getattr(session, '_pending_workflow_patch', None)):
        return None
    pid = record.get('owner_pid')
    if type(pid) is not int or not 0 < pid < 2**31:
        return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        pass
    except OSError:
        return None
    else:
        return None
    goal = session.goal_contract.to_dict()
    state = session._runtime_snapshot() or {}
    if (state.get('status') != 'completed' or state.get('user_paused')
            or (state.get('username'), state.get('conv_id')) != (username,conv_id)
            or digest(goal) != record.get('goal_sha256')):
        return None
    for binding in record['native_bindings']:
        node = state['nodes'].get(binding['step_id']) or {}
        if (node.get('status') != 'succeeded' or not node.get('token')
                or node['token'] != binding.get('token')
                or node.get('attempt_id') != binding.get('attempt_id')
                or (node.get('job_ids') or []) != binding.get('job_ids')):
            return None
    root = Path(session._evidence_root)
    key = record.get('draft_id','')
    if (len(key) != 64 or any(c not in '0123456789abcdef' for c in key)
            or root.resolve(strict=True) != root or root.parent.name != conv_id
            or root.parent.parent.name != username):
        return None
    path = root / ('answer-draft-' + key + '.json')
    if str(path) != record.get('evidence_path'):
        return None
    with os.fdopen(os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK),'rb') as f:
        info = os.fstat(f.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or not 0 < info.st_size <= 4*1024**2:
            return None
        saved = json.loads(f.read(info.st_size+1))
    text = saved['text']
    event = saved['review_event']
    identity = draft_identity(username, conv_id, uid, goal, text, event)
    if (identity['draft_id'] != key or json.loads(json.dumps(identity)) != saved['draft']
            or text != session.last_text or not sources_unchanged(identity['sources'])):
        return None
    return event['payload']['question'], text
