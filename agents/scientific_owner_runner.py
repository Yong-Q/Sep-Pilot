"""Isolated, bounded owner-review dialogue; native controller retains all writes."""
import copy
import hashlib
import json
import os
import stat
from pathlib import Path
from .owner_review_diagnostics import ReviewFailure


def _bound_inspections(requested, inspected, binding):
    """Keep fresh inspection IDs, tolerating only this attempt's ancillary receipts."""
    if not isinstance(requested, list) or not 1 <= len(requested) <= 8:
        return []
    ancillary = {binding["dossier_call_id"], binding["producer_call_id"]}
    if any(not isinstance(item, str) or item not in inspected | ancillary for item in requested):
        return []
    return list(dict.fromkeys(item for item in requested if item in inspected))


def _allowed_read(params, paths):
    return (isinstance(params.get("path"), str) and params["path"] in paths
            and params.keys() <= {"path", "offset", "limit", "max_chars"}
            and all(type(value) is int and value >= 0 for key, value in params.items() if key != "path"))


def _read_window(data, params):
    """Page already authenticated bytes. Hash the source, describe the visible subset."""
    text = data.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    lines = text.splitlines()
    total = len(lines)
    offset = params.get("offset", 0)
    limit = params.get("limit", 0)
    if offset > total:
        return {"error": f"offset {offset} > total lines {total}"}
    snippet = "\n".join(lines[offset:offset + limit]) if limit else text
    max_chars = params.get("max_chars", 20000)
    truncated = len(snippet) > max_chars
    content = snippet[:max_chars]
    return dict(ok=True, read_only=True, path=params["path"], total_lines=total,
                offset=offset, limit=limit or total, chars=len(content), truncated=truncated,
                partial=truncated or bool(limit and (offset or limit < total)),
                sha256=hashlib.sha256(data).hexdigest(), sha256_scope="source_file", content=content)


def _prefetch_screening_batch(scope, paths, inspection, dossier):
    """Give the owner the complete small returned batch in its first model turn."""
    from .membrane import DESIGN, RESULT
    from .membrane_results import reviewed_batch

    facts = (inspection.get("method_facts") or {}).get("membrane_native")
    if (not isinstance(facts, dict) or facts.get("tool") != DESIGN
            or facts.get("summary", {}).get("mode") != "archive_screen"
            or dossier.get("verdict") != "pass" or dossier.get("failed_items") or dossier.get("reasons")
            or type(facts.get("count")) is not int or not 0 < facts["count"] <= 30
            or facts["count"] <= len(facts.get("sample", []))):
        return None

    result_path = Path(facts["root"]) / RESULT
    if str(result_path) not in paths or not any(
            item.get("path") == str(result_path) and 0 < item["size"] <= 1024**2
            for item in facts["sources"]):
        return None
    node = {**inspection, "validation_dossier": {"method_facts": inspection["method_facts"]}}
    try:
        batch = reviewed_batch(scope, node, facts)
    except (ValueError, OSError, TypeError, KeyError, IndexError, AttributeError) as exc:
        raise ReviewFailure("evidence_invalid") from exc
    if not batch:
        return None

    # Keep diagnostics and CIF headers (including serializer caveats), without
    # repeating the partial JSON or long coordinate dumps in the model view.
    sources = {item["path"] for item in facts["sources"]}
    excerpts = []
    for item in dossier.get("diagnostic_excerpts", []):
        path = Path(item["path"])
        if path == Path(RESULT):
            continue
        if (path.suffix.lower() == ".cif" and str(result_path.parent / path) in sources
                and item["text"].startswith("# Geometry-preserving serializer;")
                and len(item["text"]) > 1536):
            item = dict(item, text=item["text"][:1024] + "\n[coordinate excerpt shortened]\n"
                        + item["text"][-256:], partial=True)
        excerpts.append(item)
    dossier["diagnostic_excerpts"] = excerpts
    return batch


def run_owner_review(actor, event, *, control_valid):
    from .agent import Agent
    from .defns import resolve_agent, _tool
    from .watch_context import get_context
    from .workload_budget import _owned_fd
    if not callable(control_valid):
        raise ReviewFailure('identity_mismatch')
    binding=copy.deepcopy((event.get('payload') or {}).get('review_binding') or {})
    owner=get_context()
    required=('username','conv_id','workflow_id','step_id','token','attempt_id','contract_sha256','producer_call_id','dossier_call_id')
    if (event.get('kind')!='worker_scientific_owner_review' or any(not isinstance(binding.get(k),str) or not binding[k] for k in required)
            or any(owner.get(k)!=binding[k] for k in ('username','conv_id'))
            or not isinstance(binding.get('allowed_read_paths'),list)):
        raise ReviewFailure('identity_mismatch')
    contract=copy.deepcopy((event.get('payload')or{}).get('review_contract'))
    if (not isinstance(contract,dict) or hashlib.sha256(json.dumps(contract,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()!=binding['contract_sha256']):
        raise ReviewFailure('identity_mismatch')
    original=resolve_agent(contract.get('agent'))
    scope=Path(actor._evidence_root).absolute().parent
    if scope.name!=binding['conv_id'] or scope.parent.name!=binding['username']:
        raise ReviewFailure('identity_mismatch')
    paths=set()
    for value in binding['allowed_read_paths']:
        if not isinstance(value,str):raise ReviewFailure('evidence_invalid')
        path=Path(value)
        if not path.is_absolute() or '..' in path.parts or not path.is_relative_to(scope):
            raise ReviewFailure('evidence_invalid')
        paths.add(str(path))
    def guard():
        # The controller distinguishes goal/turn/attempt supersession before
        # the cooperative interrupt callback collapses these to one boolean.
        if control_valid() is not True or actor._interrupt_requested():
            raise ReviewFailure('controls_changed')
        current=get_context()
        if any(current.get(k)!=binding[k] for k in ('username','conv_id')):
            raise ReviewFailure('controls_changed')
    guard()
    role=Agent(name=original.name,model=original.model,max_turns=3,
        instructions=('Review only this exact native workflow node and attempt against its approved scientific contract. '
            'Review the dossier and the supplied fresh native inspection. Cite its inspection_call_id for finish. Unknown convergence remains unknown. '
            'Do not assume numeric presence proves convergence, completeness or scientific suitability. '
            'Use finish_workflow_node only to REQUEST the original controller finish gate with actual inspection call IDs. '
            'This dialogue cannot finish, submit, retry, revalidate, write, cancel, change scope or hand off. '
            'If evidence is unsupported or insufficient, explain the missing evidence and stop. Never invent success.'),
        functions=[_tool(n)for n in ('inspect_workflow_result','read_file','finish_workflow_node')])
    restriction=role.instructions
    role.instructions = restriction + (
        " Evaluate method, inputs, units and scope. A negative screening outcome can be valid. "
        "Keep predictions, historical measurements and physical validation distinct. "
        "If returned_batch is present, it covers the returned rows in native order, not the entire archive. "
        "A read_file source hash covers the original bytes. A partial window only shows an excerpt. "
        "Any unresolved scientific caveat must remain visible in the conclusion.")
    previous=actor.current_agent
    actor.current_agent=role
    start=len(actor.memory.tool_call_log)
    evidence_ids=set();finish=None;summary='';used=0;remaining=8*1024*1024
    try:
        # Inspection is mandatory for any finish. Execute it against the bound
        # step before calling the model, then give the reviewer its real ID.
        callback = getattr(actor, "_on_workflow_result_inspect", None)
        if not callable(callback):
            raise ReviewFailure("identity_mismatch")
        raw = callback(binding["step_id"])
        guard()
        if (not isinstance(raw, dict) or raw.get("status") != "inspected" or raw.get("read_only") is not True
                or raw.get("contract") != contract or raw.get("job_ids") != binding["job_ids"]
                or any(raw.get(k) != binding[k] for k in ("step_id", "token", "attempt_id", "workflow_id", "plan_version", "goal_version"))
                or raw.get("owner") != [binding["username"], binding["conv_id"]]
                or raw.get("source_execution_call_id") != binding["producer_call_id"]
                or any(raw.get(k) for k in ("error", "blocked", "unsupported"))):
            raise ReviewFailure("evidence_invalid")
        actor.memory.record_tool_call(role.name, "inspect_workflow_result", {"step_id": binding["step_id"]},
                                      json.dumps(raw, ensure_ascii=False, allow_nan=False))
        inspection_id = actor.memory.tool_call_log[-1]["call_id"]
        evidence_ids.add(inspection_id)
        used += 1
        dossier = copy.deepcopy(event["payload"].get("validation_dossier") or {})
        if dossier.get("method_facts") == raw.get("method_facts"):
            dossier.pop("method_facts", None)
        review = dict(inspection_call_id=inspection_id, inspection=raw, validation_dossier=dossier)
        if contract.get('tool') == 'run_cdft' and raw.get('controller_evidence'):
            role.instructions += (
                ' For cDFT, controller_evidence describes current attempt checks performed outside the file parser. '
                'The cdft_native ownership and producer flags describe only what standalone file parsing could prove. '
                'A matched_preparation_manifest ties the approved recipe and recorded input hashes to the inspected '
                'files. Check it against the requested settings and report any unconfirmed links. A matching resource review ID '
                'links scheduling records only and is not a new scientific condition or authorization. '
                'Distinguish approved input settings from independently authenticated gas, force field or solver identity. '
                'For a request limited to finite outputs, assess coverage, actual native inputs, units, values and any '
                'discrepancies. If supported, request finish with the inspection ID and state limitations. '
                'Do not require an unrelated certification or approval simply because the node awaits this review. '
                'Never claim unobserved conditions or convergence, or waive missing required evidence.')
        batch = _prefetch_screening_batch(scope, paths, raw, dossier)
        if batch:
            review["returned_batch"] = batch
            remaining -= batch["size"]
            guard()
        actor.messages.append({"role": "user", "content": "[NATIVE SCIENTIFIC OWNER REVIEW]\n" +
                               json.dumps(review, ensure_ascii=False, default=str)})
        actor._checkpoint("scientific_owner_review_native_calls")
        for _ in range(3):
            guard()
            response=actor._call_api(role)
            guard()
            actor.messages.append({'role':'assistant','content':response.content})
            calls=[b for b in response.content if getattr(b,'type','')=='tool_use']
            if not calls:
                summary='\n'.join(getattr(b,'text','')for b in response.content if getattr(b,'type','')=='text')[:16000]
                break
            results=[]
            for call in calls:
                guard();used+=1
                params=call.input
                raw={'blocked':True,'executed':False,'reason':'restricted scientific owner-review capability'}
                eligible=False
                if used<=8 and isinstance(params,dict):
                    if call.name=='inspect_workflow_result' and params=={'step_id':binding['step_id']}:
                        callback=getattr(actor,'_on_workflow_result_inspect',None)
                        if callable(callback):
                            raw=callback(binding['step_id'])
                            guard()
                            eligible=(isinstance(raw,dict) and raw.get('status')=='inspected' and raw.get('read_only')is True
                                and not any(raw.get(k)for k in ('error','blocked','unsupported'))
                                and all(raw.get(k)==binding[k]for k in ('step_id','token','attempt_id','workflow_id','plan_version','goal_version'))
                                and raw.get('owner')==[binding['username'],binding['conv_id']]
                                and raw.get('job_ids')==binding['job_ids']
                                and raw.get('source_execution_call_id')==binding['producer_call_id']
                                and isinstance(raw.get('contract'),dict)
                                and hashlib.sha256(json.dumps(raw['contract'],sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()==binding['contract_sha256'])
                            if not isinstance(raw,dict) or (raw.get('status')=='inspected' and not eligible):
                                raw={'blocked':True,'executed':False,'reason':'native inspection identity does not match this review binding'}
                    elif call.name == 'read_file' and _allowed_read(params, paths):
                        fd=_owned_fd(scope,Path(params['path']))
                        try:
                            before=os.fstat(fd)
                            if not stat.S_ISREG(before.st_mode) or not 0 < before.st_size <= min(2*1024*1024, remaining):
                                raise ReviewFailure('evidence_invalid')
                            chunks=[];count=0
                            while count<=before.st_size:
                                chunk=os.read(fd,min(65536,before.st_size+1-count))
                                if not chunk:break
                                chunks.append(chunk);count+=len(chunk)
                            data=b''.join(chunks);after=os.fstat(fd)
                        finally:os.close(fd)
                        linked=_owned_fd(scope,Path(params['path']))
                        try:visible=os.fstat(linked)
                        finally:os.close(linked)
                        identity=lambda s:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
                        if len(data)!=before.st_size or identity(before)!=identity(after) or identity(after)!=identity(visible):
                            raise ReviewFailure('sources_changed')
                        remaining-=len(data)
                        raw = _read_window(data, params)
                        guard()
                    elif call.name=='finish_workflow_node' and set(params)=={'step_id','evidence_call_ids','conclusion'}:
                        ids=params.get('evidence_call_ids');conclusion=params.get('conclusion')
                        inspections = _bound_inspections(ids, evidence_ids, binding)
                        if (params.get("step_id") == binding["step_id"] and inspections
                                and isinstance(conclusion, str) and 10 <= len(conclusion.strip()) <= 16000):
                            finish = {**copy.deepcopy(params), "evidence_call_ids": inspections}
                            raw = dict(ok=True, finish_requested=True, applied=False, scientific_acceptance=False)
                        else:
                            raw = dict(blocked=True, executed=False, step_id=binding["step_id"],
                                       valid_inspection_ids=sorted(evidence_ids),
                                       reason="Cite the current inspection and give a factual conclusion of at least 10 characters.")
                guard()
                encoded=json.dumps(raw,ensure_ascii=False,default=str)
                failed=not isinstance(raw,dict) or bool(raw.get('error') or raw.get('blocked') or raw.get('isError') or raw.get('ok')is False)
                actor.memory.record_tool_call(role.name,call.name,params,encoded,failed=failed)
                if eligible:
                    inspection_id = actor.memory.tool_call_log[-1]['call_id']
                    evidence_ids.add(inspection_id)
                    # The durable call is recorded before exposing its actual ID to the reviewer.
                    encoded = json.dumps({**raw, 'inspection_call_id': inspection_id}, ensure_ascii=False)
                results.append({'type':'tool_result','tool_use_id':call.id,'content':encoded})
            actor.messages.append({'role':'user','content':results})
            actor._checkpoint('scientific_owner_review_native_calls')
            guard()
            if finish or used>=8:break
        guard()
        result={'status':'finish_requested'if finish else'incomplete','finish_request':finish,
            'reason':summary or ('Native controller must validate evidence and apply the original finish gate.'if finish else'No evidence-backed finish request obtained.'),
            'evidence_calls':copy.deepcopy(actor.memory.tool_call_log[start:]),'review_binding':binding,
            'tool_calls_used':used,'applied':False,'retry_granted':False,'scientific_acceptance':False}
        actor._checkpoint('scientific_owner_review_stage_receipt')
        guard()
        return result
    finally:
        actor.current_agent=previous
