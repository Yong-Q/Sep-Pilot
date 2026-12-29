"""Rebind existing cDFT evidence for answer review, without changing native facts."""
import io
import math
import shlex
from pathlib import Path
import warnings

from .cdft_partial_recovery import prove_completed_attempt
from .cdft_result_facts import _input_facts, _outputs, mixture_trace
from .report_recovery import _OwnedFiles
from .workload_context import _read_regular
from .workflow_result_inspection import _cdft_preparation_context, _cdft_resource_context


def _framework(cif, dat, uff):
    """Only unexpanded P1 inputs with one full-occupancy atom loop are supported."""
    import numpy as np
    from ase.io.cif import parse_cif
    from .ml_cif_features import _symmetry_scope
    from .raspa_cif_normalization import normalize_raspa_cif_bytes
    normalize_raspa_cif_bytes(cif)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        block, = parse_cif(io.BytesIO(cif))
        if _symmetry_scope(block, np) != 'explicit_P1_identity':
            raise ValueError('unsupported symmetry')
        if any(block.get(k) is not None for k in ('_atom_site_disorder_group','_atom_site_disorder_assembly')):
            raise ValueError('unsupported disorder')
        if any(float(v)!=1 for k in ('_atom_site_occupancy','_atom_site_symmetry_multiplicity')
               for v in block.get(k, [])):
            raise ValueError('unsupported occupancy')
        atoms = block.get_unsymmetrized_structure()
    native = _input_facts(dat)
    lines = dat.decode('ascii').splitlines()
    start = lines.index('Number_of_solute_atoms')
    rows = lines[start+3:]
    if not 0 < len(atoms) == int(lines[start+1]) == len(rows) <= 50000:
        raise ValueError('site count mismatch or expansion')
    match = np.allclose(atoms.cell.cellpar(), native['lengths_A']+native['angles_deg'], rtol=0, atol=5.1e-7)
    coords, parameters, max_q = bool(match), True, 0.
    for symbol, pos, line in zip(atoms.get_chemical_symbols(), atoms.positions, rows):
        _,x,y,z,sigma,epsilon,charge = map(float,line.split())
        if not all(math.isfinite(v) for v in (x,y,z,sigma,epsilon,charge)):
            raise ValueError('nonfinite framework parameter')
        coords &= all(abs(u-v)<=5.1e-7 for u,v in zip(pos,(x,y,z)))
        parameters &= all(abs(u-v)<=5.1e-7 for u,v in zip(uff[symbol],(sigma,epsilon)))
        max_q = max(max_q, abs(charge))
    return dict(listed_sites=len(rows), coordinates_and_cell_match=coords,
                framework_UFF_sigma_epsilon_match=parameters, maximum_absolute_framework_charge_e=max_q)


def _compare_structures(files, attempt, sources, native):
    from .installations import cdft_installation_files
    if not 1 <= len(sources) <= 12:
        raise ValueError('bounded comparison unavailable')
    cif_dir = files.owned(attempt['arguments']['cif_dir'])
    layout = cdft_installation_files(Path(__file__).resolve().parents[1], {'action':'expand'})
    asset = layout['framework_forcefield'][0]
    params, digest = _read_regular(asset,limit=1024**2)
    uff = {}
    for line in params.decode('utf-8').splitlines()[1:]:
        parts = line.split()
        if len(parts)>=3 and not parts[0].startswith('#'):
            uff.setdefault(parts[0],tuple(map(float, parts[1:3])))
    remaining, rows = 8*1024**2, {}
    for source in sources:
        filename = source['path']
        if Path(filename).name != filename or not filename.endswith('.dat'):
            raise ValueError('invalid input member')
        name = Path(filename).stem
        cif_path = files.owned(cif_dir/(name+'.cif'))
        dat_path = files.owned(Path(attempt['input_dir'])/filename)
        raw, cif_sha = _read_regular(cif_path,limit=min(remaining,2*1024**2))
        remaining -= len(raw)
        dat, dat_sha = _read_regular(dat_path,limit=min(remaining,2*1024**2))
        remaining -= len(dat)
        staged = files.owned(Path(attempt['work_dir'])/'input_dir'/name/'input.dat')
        _, staged_sha = _read_regular(staged,limit=min(remaining,2*1024**2))
        remaining -= len(dat)
        if (dat_sha != source['sha256'] or staged_sha != dat_sha
                or native['materials'][name]['artifacts'][str(staged)]['sha256'] != dat_sha):
            raise ValueError('submitted input mismatch')
        rows[name] = dict(cif={'path':str(cif_path),'sha256':cif_sha},
                          staged_input={'path':str(staged),'sha256':dat_sha}, **_framework(raw,dat,uff))
    return dict(materials=rows, framework_reference={'path':str(asset),'sha256':digest},
                scope='Current listed P1 sites and configured UFF parameters versus the staged input. '
                      'Matching values do not certify a solver build, a historical CIF hash or convergence.')


def _batch_request(data, resources):
    """Read only the known cDFT CPU submission template. No shell evaluation."""
    aliases={'-J':'name','-p':'partition','-w':'nodelist','-t':'walltime','-e':'stderr','-o':'stdout',
             '--nodes':'nodes','--ntasks':'ntasks','--cpus-per-task':'cpus','--mem':'mem'}
    fields={}
    for line in data.decode('utf-8').splitlines():
        if not line.strip() or line.startswith('#!'):
            continue
        if not line.startswith('#SBATCH '):
            break
        tokens=shlex.split(line[len('#SBATCH '):])
        if len(tokens)==1:
            tokens=tokens[0].split('=',1)
        if len(tokens)!=2 or tokens[0] not in aliases or aliases[tokens[0]] in fields:
            return {'status':'unrecognized_directives'}
        fields[aliases[tokens[0]]]=tokens[1]
    if (fields.get('nodes')!='1' or fields.get('ntasks')!='1'
            or not fields.get('cpus','').isdigit() or not fields.get('mem','').endswith('M')
            or not fields['mem'][:-1].isdigit()):
        return {'status':'unrecognized_directives'}
    request={'nodelist':fields.get('nodelist'),'partition':fields.get('partition'),
             'walltime':fields.get('walltime'),'memory_mb':int(fields['mem'][:-1]),
             'num_processes':int(fields['cpus'])}
    return {'status':'parsed', 'one_task_cpu_request':request, 'explicit_GPU_directive':False,
            'matches_submission_receipt':all(resources.get(k)==v for k,v in request.items() if v is not None),
            'scope':'Saved #SBATCH directives only. No live or historical hardware allocation is inferred.'}


def delivery_evidence(state, step, root, native):
    """Only attach evidence from the exact original approved completed attempt."""
    from .job_watch import get_watch
    node = state['nodes'][step]
    jobs = {str(j):get_watch().get(str(j)) or {} for j in node.get('job_ids', [])}
    attempt = prove_completed_attempt(state,step,root,state['goal_contract'],jobs,inspection=True)
    if native['work_dir'] != attempt['work_dir']:
        raise ValueError('different work directory')
    files = _OwnedFiles(root,attempt['owner'])
    try:
        sources = native['original_input_facts']['inputs']
        prep, _ = _cdft_preparation_context(state,node,files,sources,attempt)
        resources = (node.get('result') or {}).get('execution_resources',{})
        observation = dict(job_id=attempt['job_id'], scheduler_status='COMPLETED',
                           reported_node=jobs[attempt['job_id']].get('node'),
                           producer_call_id=attempt['execution_call_id'],
                           producer_sources=[{k:attempt[f][k] for k in ('path','size','sha256')}
                                             for f in ('execution_evidence','producer_checkpoint','script')],
                           preparation=prep, resource_review=_cdft_resource_context(node,attempt),
                           submission_request={k:resources[k] for k in ('nodelist','partition','num_processes',
                                               'memory_mb','walltime') if k in resources},
                           scope='Scheduler, owner, ledger, checkpoint and submission receipt matched. '
                                 'Resource review IDs are scheduling metadata. Requested amounts are not measured usage.')
        script, script_sha = _read_regular(Path(attempt['script']['path']),limit=1024**2)
        if script_sha != attempt['script']['sha256']:
            raise ValueError('batch script changed')
        observation['script_request'] = _batch_request(script, resources)
        # A planner can omit a review ID that is minted at dispatch. Bind
        # the final receipt where available, without treating it as Slurm usage.
        context = observation['resource_review']
        context['contract_review_id'] = node['contract']['arguments'].get('resource_review_id')
        contract_args = node['contract']['arguments']
        declared = {k:v for k,v in contract_args.items()
                    if k in ('nodelist','partition','num_processes','memory_mb','walltime')}
        context['dispatch_request_matches_contract'] = (
            all(k in resources and resources[k] == v for k,v in declared.items()) if declared else None)
        try:
            review, ref = files.read(files.root/'resource_review.json', as_json=True)
            if (isinstance(review, dict) and isinstance(review.get('resource_allocations'), dict)
                    and review == node.get('resource_review')
                    and (review.get('resource_allocations') or {}).get(step) == node.get('resource_allocation')
                    and context['status'] == 'matching_review_id'):
                context['matching_native_review'] = {k:ref[k] for k in ('path','size','sha256')}
        except (OSError, ValueError):
            pass
        # Earlier dossiers retained only the hashes of mixed-component logs.
        # Keep those dossiers untouched and bind printed samples as new observations.
        gases = native.get('gases') or []
        if 1 <= len(gases) <= 64 and len(sources) <= 12:
            logs = {}
            for name, material in (native.get('materials') or {}).items():
                if len(logs) >= 12 or Path(name).name != name or name in ('', '.', '..'):
                    break
                log = files.owned(Path(attempt['work_dir'])/'input_dir'/name/'solver.log')
                expected = material.get('artifacts',{}).get(str(log),{})
                if not 0 < expected.get('size',0) <= 512*1024:
                    continue
                raw, digest = _read_regular(log,limit=512*1024)
                if digest != expected.get('sha256'):
                    raise ValueError('native solver log changed')
                total = material.get('output_facts',{}).get('total_density_molec_A3')
                text = raw.decode('utf-8', errors='replace')
                trace = (mixture_trace(text,gases,total) if len(gases)>1 else material.get('minimization_trace'))
                # Report only known native markers, never arbitrary log text.
                markers = {'时间已写入 time.txt','plan free ok','array free ok','fftw free ok','mx free ok'}
                tail = [line.strip() for line in text.splitlines()[-10:] if line.strip() in markers]
                logs[name]=dict(path=str(log),sha256=digest,trace=trace,cleanup_messages=tail,
                                scope='Log markers and printed values alone do not establish convergence.')
                output = log.with_name('output.dat')
                expected = material.get('artifacts',{}).get(str(output),{})
                if 0 < expected.get('size',0) <= 128*1024:
                    data, sha = _read_regular(output,limit=128*1024)
                    if sha != expected.get('sha256'):
                        raise ValueError('native output changed')
                    parsed = _outputs(data, gases)
                    ratios = {g:v['max_density_over_bulk_dimensionless'] for g,v in parsed['components'].items()
                              if 'max_density_over_bulk_dimensionless' in v}
                    if ratios:
                        logs[name]['native_peak_ratios'] = dict(path=str(output),sha256=sha,
                            max_density_over_bulk=ratios,unit='dimensionless', printed_column='Max_density/bulk')
            if logs:
                observation['solver_log_observations']=logs
        if prep['status']=='matched_preparation_manifest':
            try:
                observation['structure_comparison']=_compare_structures(files,attempt,sources,native)
            except (ValueError, OSError, TypeError, KeyError, IndexError, ImportError, Warning, ArithmeticError, AssertionError):
                observation['structure_comparison']={'status':'unverified'}
        return observation
    finally:
        files.close()
