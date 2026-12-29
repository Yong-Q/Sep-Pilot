"""Fresh native result facts without workflow, contract, or ledger mutations."""
import copy
import hashlib
import json


def native_inspection_kind(contract):
    """One supported native-method table for inspection, provenance and finish.

    This selects a fact type only. Owner, execution, bytes and scientific
    acceptance still require their original independent native proofs.
    """
    from .gcmc_results import TOOLS
    if not isinstance(contract, dict):
        return None
    tool = contract.get('tool')
    if not isinstance(tool,str):
        return None
    from .membrane import ADAPTERS
    if tool in ADAPTERS:
        return 'membrane_native'
    if tool in TOOLS:
        return 'gcmc_native'
    if (tool == 'run_cdft' and isinstance(contract.get('arguments'),dict)
            and contract['arguments'].get('action') == 'submit'):
        return 'cdft_native'
    return None


def inspect_workflow_result(runtime, step_id, *, expected_token=None, control_valid=None):
    """The caller binds this to its owned Session and records the returned evidence.

    Supports GCMC, typed cDFT submissions, accepted MD runs, Zeo++,
    local analysis and site membrane model receipts.
    Other capabilities fail explicitly, without inspecting arbitrary paths.
    """
    from .gcmc_results import proof_files_unchanged
    from .membrane import ADAPTERS
    from .recovery import RecoveryGate

    if not isinstance(step_id, str) or not step_id or len(step_id) > 256:
        raise ValueError('result inspection requires one owned workflow step')
    main = runtime.main
    state = runtime.snapshot()
    node = state.get('nodes', {}).get(step_id)
    if not isinstance(node, dict):
        raise ValueError('result inspection step does not exist in this workflow')
    if (state.get('username'), state.get('conv_id')) != (runtime.username, runtime.conv_id):
        raise PermissionError('result inspection belongs to a different Session owner')
    native_kind = native_inspection_kind(node.get('contract'))
    is_cdft = native_kind == 'cdft_native'
    local = (node.get('contract') or {}).get('tool') in {'run_analysis_sandbox', 'compare_paired_metrics'}
    pore = (node.get('contract') or {}).get('tool') == 'run_pore_analysis'
    md = ((node.get('contract') or {}).get('tool') == 'run_md_optimize'
          and (node['contract'].get('arguments') or {}).get('mode') == 'md')
    if native_kind is None and not local and not pore and not md:
        return {'status': 'unsupported', 'read_only': True, 'executed': False,
                'step_id': step_id, 'error': 'native result inspection is not implemented for this tool/action',
                'supported_capabilities': {'run_gcmc_isotherm':['native_results'],'run_gcmc_batch':['native_results'],
                                           'run_cdft':['submit:existing_typed_dossier'],
                                           'run_md_optimize':['md:existing_typed_dossier'],
                                           **{name: ['membrane_native'] for name in ADAPTERS}},
                'available_read_only_tools':['read_file','get_tool_schema']}
    token = node.get('token')
    goal = copy.deepcopy(main.goal_contract.to_dict())
    # An isolated owner reviews a bound attempt across chat/lifecycle turns.
    # Its authority ends on a new user epoch, interrupt or actor replacement.
    # Interactive reads still belong to the precise requesting turn.
    turn = getattr(main, '_api_turn_id', None)
    if expected_token is not None and hasattr(main, '_native_workflow_control'):
        from .workflow_user_control import workflow_control_guard
        turn_current = workflow_control_guard(main, runtime.username, runtime.conv_id)
    else:
        def turn_current():
            return getattr(main, '_api_turn_id', None) == turn
    identity_fields = ('token', 'attempt_id', 'job_ids', 'contract', 'result_ref', 'result',
                       'status', 'jobs_confirmed_terminal', 'tool_returned', 'dispatch_phase', 'started_at')
    if is_cdft or md:
        identity_fields += ('effective_arguments', 'resource_review', 'resource_allocation', 'validation_dossier')
    identity = {key: copy.deepcopy(node.get(key)) for key in identity_fields}
    upstream, upstream_identity = None, {}
    if is_cdft:
        preparation = (node['contract'].get('input_bindings') or {}).get('input_dir')
        if isinstance(preparation, dict) and isinstance(preparation.get('step_id'), str):
            upstream = preparation['step_id']
            upstream_node = state['nodes'].get(upstream) or {}
            upstream_identity = {key: copy.deepcopy(upstream_node.get(key)) for key in identity_fields + ('phase',)}
    ledger = RecoveryGate(path=runtime.root / 'recovery_state.json')
    ledger_fields = ('attempt_id', 'tool', 'params', 'fingerprint', 'job_ids', 'status', 'last_result')
    watch_fields = ('username', 'conv_id', 'tool', 'attempt_id', 'recovery_key',
                    'terminal', 'failed', 'state', 'work_dir')
    if md:
        watch_fields += ('job_id', 'node')
    def native_authority():
        entry = ledger.snapshot().get(node.get('recovery_key'), {})
        jobs = {str(job): runtime.job_watch.get(str(job)) or {} for job in node.get('job_ids', [])} if runtime.job_watch else {}
        return {'ledger': {key: copy.deepcopy(entry.get(key)) for key in ledger_fields},
                'jobs': {job: {key: copy.deepcopy(item.get(key)) for key in watch_fields}
                         for job, item in jobs.items()}}
    native_binding = native_authority()

    def current():
        # Scheduler/ledger reads precede the final current-turn and runtime CAS.
        # No counters or unrelated observer timestamps are part of this identity.
        native_current = native_authority()
        visible = runtime.snapshot()
        current_node = visible.get('nodes', {}).get(step_id, {})
        if (runtime.main is not main or main.goal_contract.to_dict() != goal
                or not turn_current()
                or main._awaiting_plan_approval or main._pending_workflow_patch
                or (expected_token is not None and expected_token != token)
                or (control_valid is not None and (not callable(control_valid) or control_valid() is not True))
                or (visible.get('username'), visible.get('conv_id')) != (runtime.username, runtime.conv_id)
                or visible.get('plan_version') != state.get('plan_version')
                or visible.get('goal_contract') != state.get('goal_contract')
                or native_current != native_binding
                or any((visible['nodes'].get(upstream) or {}).get(key) != value
                       for key, value in upstream_identity.items())
                or any(current_node.get(key) != value for key, value in identity.items())):
            raise ValueError('owned result inspection was superseded or its native attempt changed')

    current()
    if md:
        from .md_production import inspect_owned_production
        observation = inspect_owned_production(runtime.root, state, step_id, goal, native_binding)
        current()
        return observation
    if pore:
        observation = dict(step_id=step_id, read_only=True, no_resubmission=True,
                           node_status=node['status'], job_ids=node.get('job_ids') or [])
        if node['status'] not in {'prefinish', 'succeeded'}:
            return dict(observation, status='not_ready')
        from .scientific_review import native_result_sources
        sources = native_result_sources(state, runtime.root/'evidence', selected_steps={step_id})
        facts = sources[0]['method_facts'].get('pore_native') if len(sources)==1 else None
        if not facts:
            raise ValueError('No verified Zeo++ results for this attempt')
        current()
        return dict(observation, status='inspected', method_facts={'pore_native':facts},
                    evidence_call_id=sources[0]['call_id'], scientific_acceptance_unchanged=True)
    if local:
        result = _inspect_analysis(runtime, state, step_id, goal)
        current()
        return result
    if native_kind == 'membrane_native':
        from .membrane_results import inspect
        result = inspect(runtime, state, step_id, native_binding)
        current()
        return result
    if is_cdft:
        if node.get('status') in {'running', 'waiting_jobs', 'pending'}:
            return dict(status='not_ready', read_only=True, executed=False, step_id=step_id,
                        node_status=node['status'], job_ids=node.get('job_ids') or [],
                        next_action='Wait for the existing job notification. No result inspection or new submission is needed.')
        return _inspect_cdft_dossier(runtime,state,node,goal,step_id,current)
    proof = runtime._gcmc_result_repair_proof(step_id, token, inspection=True)
    current()
    if not proof_files_unchanged(proof, runtime.root):
        raise ValueError('native result evidence changed after inspection')
    current()  # stat/read operations may release the GIL; recheck after them.
    digest = hashlib.sha256(json.dumps(proof, sort_keys=True, ensure_ascii=False,
                                      allow_nan=False).encode()).hexdigest()
    return {'status': 'inspected', 'read_only': True, 'no_resubmission': True,
            'workflow_id': runtime.workflow_id, 'owner': [runtime.username, runtime.conv_id],
            'step_id': step_id, 'token': token, 'attempt_id': node.get('attempt_id'),
            'job_ids': copy.deepcopy(proof['job_ids']), 'plan_version': state['plan_version'],
            'goal_version': goal['version'], 'contract': copy.deepcopy(node['contract']),
            'source_execution_call_id': proof['execution_call_id'],
            'source_execution_sha256': proof['execution_evidence_sha256'],
            'provenance_sha256': digest, 'method_facts': {'gcmc_native': proof['native']},
            'scientific_acceptance_unchanged': True,
            'statistical_convergence_established': False}


def _inspect_analysis(runtime, state, step_id, goal):
    """Observe an owned, finished local node without granting scientific acceptance."""
    from .report_recovery import _same
    from .workflow_patch import execution_contract
    node = state['nodes'][step_id]
    contract = node['contract']
    approved = [n for n in goal.get('approved_nodes', []) if n.get('step_id') == step_id]
    if (goal.get('approved_plan_version') != state.get('plan_version')
            or goal.get('version') != state.get('goal_contract', {}).get('version')
            or len(approved) != 1 or not _same(execution_contract(approved[0]), execution_contract(contract))):
        raise ValueError('local analysis is not bound to the current approved plan')
    receipt = dict(step_id=step_id, read_only=True, executed=False, no_resubmission=True,
                   node_status=node.get('status'), phase=node.get('phase'),
                   plan_version=state['plan_version'], scientific_acceptance=False)
    if node.get('status') != 'succeeded':
        return dict(receipt, status='not_ready')
    if not node.get('token') or node.get('phase') != 'finish' or not node.get('tool_returned'):
        raise ValueError('missing completed local analysis receipt')
    if contract['tool'] == 'run_analysis_sandbox':
        from .sandbox_recipe import sandbox_review_source
        source = sandbox_review_source(runtime.root, state, step_id, 2 * 1024**2)
        if not source:
            raise ValueError('sandbox source or published artifacts could not be verified')
        return dict(receipt, status='inspected', **{key: source[0][key] for key in (
            'artifact_observations', 'input_sources', 'sandbox_correction_attempts', 'call_id')})
    from .scientific_review import _paired_source
    source, _ = _paired_source(state, step_id, runtime.root, 2 * 1024**2)
    return dict(receipt, status='inspected', metrics=source['method_facts']['paired_metrics'])


def _cdft_preparation_context(state, node, files, sources, attempt):
    """Attach a linked, approved input recipe only when its actual bytes match."""
    from .local_preparation_recovery import checkpoint_call_witness
    from .recovery import result_object
    from .report_recovery import _same
    from .workflow_patch import execution_contract

    contract = node['contract']
    binding = (contract.get('input_bindings') or {}).get('input_dir')
    if not isinstance(binding, dict) or not binding.get('step_id'):
        return {'status': 'not_bound'}, []
    step = binding['step_id']
    upstream = state['nodes'].get(step) or {}
    approved = [c for c in state['goal_contract'].get('approved_nodes', []) if c.get('step_id') == step]
    producer = upstream.get('contract') or {}
    ref = upstream.get('result_ref') or {}
    cid = ref.get('call_id')
    if (step not in contract.get('depends_on', []) or upstream.get('status') != 'succeeded'
            or upstream.get('phase') != 'finish' or producer.get('tool') != 'run_cdft'
            or producer.get('arguments', {}).get('action') != 'inputs'
            or len(approved) != 1 or execution_contract(approved[0]) != execution_contract(producer)
            or not isinstance(cid, str) or not cid.isalnum()
            or ref.get('evidence_path') != str(files.root / 'evidence' / (cid + '.json'))):
        return {'status': 'unconfirmed'}, []
    call, fact = files.read(ref['evidence_path'], as_json=True)
    result = result_object(call.get('result'))
    manifest = result.get('input_manifest') or {}
    args = upstream.get('effective_arguments') or producer['arguments']
    if (call.get('call_id') != cid or call.get('tool') != 'run_cdft' or call.get('failed') is not False
            or not _same(call.get('params'), args) or not _same(result, result_object(upstream.get('result')))
            or result.get('submitted') is not False or result.get('input_dir') != attempt['input_dir']
            or manifest.get('verification') != 'fresh_recipe_byte_comparison'
            or manifest.get('input_dir') != attempt['input_dir']
            or not _same(manifest.get('items'), sources)):
        return {'status': 'unconfirmed'}, []
    witness = checkpoint_call_witness(files, ref['checkpoint_path'], call, step_id=step, require_result_hash=True)
    recipe = manifest.get('native_recipe') or {}
    return {'status': 'matched_preparation_manifest', 'step_id': step, 'call_id': cid,
            'sources': [{k: f[k] for k in ('path','size','sha256')} for f in (fact,witness)],
            'matched_input_files': len(sources), 'bulk_density_unit': manifest.get('bulk_density_unit'),
            'recipe': {k: recipe[k] for k in ('gases','temperature','bulk_densities','framework_charge','ngrid','dl')
                       if k in recipe},
            'scope': 'Recorded preparation recipe and submitted input hashes. No independent physical model certification.'}, [fact,witness]


def _cdft_resource_context(node, attempt):
    """Report receipt consistency only, without granting or inferring approval."""
    args = attempt['arguments']
    review = node.get('resource_review') or {}
    allocation = node.get('resource_allocation') or {}
    review_id = args.get('resource_review_id')
    if not isinstance(review_id, str) or not review_id:
        return {'status': 'not_observed'}
    consistent = (isinstance(review, dict) and isinstance(allocation, dict)
                  and review.get('status') == 'ready' and allocation.get('budget_final') is True
                  and review.get('resource_review_id') == allocation.get('resource_review_id') == review_id)
    return {'status': 'matching_review_id' if consistent else 'unconfirmed_review_id',
            'effective_review_id': review_id}


def _inspect_cdft_dossier(runtime,state,node,goal,step_id,current):
    """Reuse typed native facts only while their actual bounded bytes still match."""
    import os
    from pathlib import Path
    from .cdft_partial_recovery import prove_completed_attempt
    from .report_recovery import _OwnedFiles
    from .workload_budget import _owned_fd
    jobs={str(job):runtime.job_watch.get(str(job)) or {} for job in node.get('job_ids',[])} if runtime.job_watch else {}
    attempt=prove_completed_attempt(state,step_id,runtime.root,goal,jobs,inspection=True)
    compact=node.get('validation_dossier') or {};call_id=compact.get('evidence_call_id')
    if not isinstance(call_id,str) or not call_id.isalnum():
        return {'status':'unavailable','read_only':True,'executed':False,'step_id':step_id,
                'error':'This attempt has no existing typed native dossier; no result was inferred.',
                'available_read_only_tools':['read_file']}
    owner={'username':runtime.username,'conv_id':runtime.conv_id}
    files=_OwnedFiles(runtime.root,owner)
    try:
        path=runtime.root/'evidence'/(call_id+'.json')
        if compact.get('evidence_path')!=str(path):raise ValueError('unowned native cDFT dossier')
        record,dossier_fact=files.read(path,as_json=True);full=record.get('result')
        if (record.get('call_id')!=call_id or record.get('failed') is not False
                or record.get('tool')!='inspect_workflow_result' or not isinstance(full,dict)
                or any(full.get(key)!=value for key,value in {'workflow_id':runtime.workflow_id,
                    'step_id':step_id,'contract':node['contract'],'job_ids':node['job_ids'],
                    'attempt_id':node['attempt_id']}.items())):
            raise ValueError('native cDFT dossier does not belong to this attempt')
        for key,value in compact.items():
            if key=='inventory' and isinstance(value,dict):
                if any(full.get(key,{}).get(k)!=v for k,v in value.items()):raise ValueError('cDFT dossier compact inventory changed')
            elif full.get(key)!=value:raise ValueError('cDFT dossier compact facts changed')
        quality=full.get('method_facts',{}).get('cdft_native')
        if not isinstance(quality,dict) or quality.get('expected_materials_verified') is not True:
            return {'status':'unavailable','read_only':True,'executed':False,'step_id':step_id,
                    'error':'No verified typed cDFT material inventory is available; convergence remains unknown.',
                    'native_dossier_path':str(path),'available_read_only_tools':['read_file']}
        work=Path(attempt['work_dir']);source=Path(attempt['input_dir']);observed=[dossier_fact];total=dossier_fact['size']
        def read_expected(name,expected):
            nonlocal total
            if len(observed)>=1024:raise ValueError('cDFT inspection file inventory exceeds bound')
            if type(expected.get('size')) is not int or not 0<=expected['size']<=128*1024*1024-total:
                raise ValueError('cDFT inspection exceeds bounded evidence budget')
            _,fact=files.read(name)
            if any(fact.get(k)!=expected.get(k) for k in ('sha256','size')):raise ValueError('native cDFT source bytes changed')
            total+=fact['size'];observed.append(fact)
        sources=quality.get('original_input_facts',{}).get('inputs') or []
        names=quality.get('expected_materials') or []
        if not sources or not 0<len(names)<=512 or len(names)!=len(set(names)):
            raise ValueError('native cDFT source membership is unavailable or ambiguous')
        absent=[]
        for item in sources:
            name=item.get('path')
            if not isinstance(name,str) or Path(name).name!=name:raise ValueError('invalid native input member')
            read_expected(source/name,{'sha256':item.get('sha256'),'size':item.get('bytes')})
        for material in names:
            if not isinstance(material,str) or material in {'.','..'} or Path(material).name!=material:raise ValueError('invalid material identity')
            facts=quality.get('materials',{}).get(material,{}).get('artifacts',{})
            for name,fact in facts.items():read_expected(name,fact)
            for filename in ('input.dat','output.dat','hr.dat','solver.log','stderr.log','execution.json'):
                missing=work/'input_dir'/material/filename
                if str(missing) not in facts:
                    try:
                        fd=_owned_fd(runtime.root,missing);os.close(fd)
                    except FileNotFoundError:absent.append(str(missing))
                    else:raise ValueError('previously absent native cDFT evidence appeared')
        if quality.get('collected_csv_sha256'):
            csvpath=work/'results.csv';_,fact=files.read(csvpath)
            if fact['sha256']!=quality['collected_csv_sha256']:raise ValueError('collected cDFT CSV changed')
            total+=fact['size'];observed.append(fact)
            if total>128*1024*1024:raise ValueError('cDFT inspection exceeds bounded evidence budget')
        else:raise ValueError('typed cDFT dossier has no collected CSV proof')
        def membership():
            values={}
            for directory in (source,work/'input',work/'input_dir'):
                fd=_owned_fd(runtime.root,directory,directory=True)
                try:
                    entries=os.listdir(fd)
                    if len(entries)>8192:raise ValueError('cDFT source membership exceeds bound')
                    values[str(directory)]=sorted(entries)
                finally:os.close(fd)
            return values
        try:
            preparation, witnesses = _cdft_preparation_context(state, node, files, sources, attempt)
        except (KeyError, ValueError, TypeError, OSError, AttributeError):
            preparation, witnesses = {'status': 'unconfirmed'}, []
        if total + sum(f['size'] for f in witnesses) <= 128*1024*1024 and len(observed) + len(witnesses) <= 1024:
            observed.extend(witnesses)
        else:
            preparation = {'status': 'unconfirmed'}
        members=membership()
        if (sorted(n[:-4] for n in members[str(source)] if n.endswith('.dat'))!=sorted(names)
                or sorted(n[:-4] for n in members[str(work/'input')] if n.endswith('.dat'))!=sorted(quality.get('input_materials',[]))
                or members[str(work/'input_dir')]!=sorted(quality.get('run_materials',[]))):
            raise ValueError('native cDFT material set changed')
        current()
        for fact in observed:
            fd=_owned_fd(runtime.root,Path(fact['path']))
            try:
                stat=os.fstat(fd);linked=os.stat(fact['path'],follow_symlinks=False)
                keys=('st_ino','st_size','st_mtime_ns','st_ctime_ns')
                actual=tuple(getattr(stat,k) for k in keys)
                if actual != tuple(getattr(linked, k) for k in keys) or actual[:2] != (fact['inode'], fact['size']):
                    raise ValueError('native cDFT evidence changed after verification')
                if actual[2:] != (fact['mtime_ns'], fact['ctime_ns']):
                    # Reopen once on metadata drift. Require the very same
                    # inode, bytes and stable visible file through the reread.
                    _, fresh = files.read(fact['path'])
                    if (fresh['sha256'] != fact['sha256'] or
                            actual != tuple(fresh[k] for k in ('inode', 'size', 'mtime_ns', 'ctime_ns'))):
                        raise ValueError('native cDFT evidence changed after verification')
                    fact.update(fresh)
            finally:os.close(fd)
        for name in absent:
            try:fd=_owned_fd(runtime.root,Path(name))
            except FileNotFoundError:continue
            else:os.close(fd);raise ValueError('native cDFT missing-evidence identity changed')
        if membership()!=members:raise ValueError('native cDFT input membership changed after inspection')
        current()
        provenance={'attempt':attempt,'dossier':dossier_fact,'native_files':observed,'absent':absent,'membership':members}
        # These are checks performed above by the controller. Preserve the
        # separate file parser's limits and original method_facts verbatim.
        binding = {'scope': 'current approved cDFT submit step and completed attempt only',
                   'execution_call_id': attempt['execution_call_id'], 'job_id': attempt['job_id'],
                   'attempt_id': attempt['attempt_id'], 'job_ownership_verified': True,
                   'execution_receipt_and_checkpoint_matched': True,
                   'scheduler_and_ledger_matched': True, 'native_source_hashes_rechecked': True,
                   'resource_review': _cdft_resource_context(node, attempt),
                   'preparation': preparation,
                   'limitations': 'No independent solver build, gas identity, force-field validation or convergence certification.'}
        return {'status':'inspected','read_only':True,'no_resubmission':True,
            'workflow_id':runtime.workflow_id,'owner':[runtime.username,runtime.conv_id],
            'controller_evidence': binding,
            'step_id':step_id,'token':node['token'],'attempt_id':node['attempt_id'],'job_ids':node['job_ids'],
            'plan_version':state['plan_version'],'goal_version':goal['version'],'contract':copy.deepcopy(node['contract']),
            'source_execution_call_id':attempt['execution_call_id'],
            'source_execution_sha256':attempt['execution_evidence']['sha256'],
            'provenance_sha256':hashlib.sha256(json.dumps(provenance,sort_keys=True,allow_nan=False).encode()).hexdigest(),
            'method_facts':copy.deepcopy(full['method_facts']),'scientific_acceptance_unchanged':True,
            'scientific_convergence_established':quality.get('scientific_convergence') is True}
    finally:files.close()
