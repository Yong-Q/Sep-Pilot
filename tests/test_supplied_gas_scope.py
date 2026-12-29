"""One directly authorized geometric job may join supplied gas observations."""
import pytest
from agents.goal_contract import GoalContract
from agents.supplied_gas_scope import supplied_gas_join


QUESTION = '请直接执行。用 Zeo++ 计算孔口。uptake.csv 为已有 GCMC 结果。按材料关联甲烷载量。'


def inputs(root):
    file = root / 'uptake.csv'
    file.write_text('material,CH4_loading_mol_kg\nX,0.2\n')
    pore = dict(step_id='pores', agent='adsorption', tool='run_pore_analysis', depends_on=[],
                arguments=dict(cif_dir=str(root/'materials'),output_csv=str(root/'pore.csv')),
                expected_outputs=[str(root/'pore.csv')])
    files = [dict(path=str(root/'pore.csv'),input_id='pores',format='csv'),
             dict(path=str(file),input_id='data',format='csv')]
    export = dict(step_id='join', agent='analyst', tool='run_analysis_sandbox', depends_on=['pores'],
                  arguments=dict(input_files=files, network_access=False, output_dir=str(root/'results'),
                                 script="import csv\nopen('/inputs/pores.csv')\nopen('/inputs/data.csv')",
                                 declared_outputs=[dict(name='joined.csv',format='csv')]),
                  expected_outputs=[str(root/'results/artifacts/joined.csv')])
    return [pore,export]


def test_initial_user_approval_survives_join_without_dropping_gas_constraints(tmp_path, monkeypatch):
    from agents.session import Session
    from agents.defns import ORCHESTRATOR
    from agents.config import AgentConfig
    from agents.task_line import TaskLineStore
    from agents.watch_context import clear_context, set_context
    root = tmp_path / 'runs/u/c'
    root.mkdir(parents=True)
    entries = inputs(root)
    (root/'materials').mkdir()
    (root/'materials/X.cif').write_text('data_X\n')
    store = TaskLineStore(str(tmp_path / 'lines.json'))
    store.begin_line('report',username='u',conv_id='c')
    monkeypatch.setattr('agents.task_line.get_store',lambda:store)
    session = Session(config=AgentConfig(api_key='test', project_root=tmp_path))
    session.current_agent = ORCHESTRATOR
    session._current_line_id = 'report'
    session.goal_contract = GoalContract.from_user_message(QUESTION)
    monkeypatch.setattr(session, '_activate_approved_workflow', lambda **kw: {'scheduled':False})
    set_context('u','c')
    try:
        changes = [dict(step_id=n['step_id'],operation='upsert',node=n) for n in entries]
        session._record_workflow_draft([dict(step_id=n['step_id'],description=n['step_id'],agent=n['agent'],
            tool=n['tool'], depends_on=n['depends_on'],missing_parameters=[]) for n in entries],
            completion_criteria='Join verified geometry with the supplied CH4 result')
        proposal = session._propose_workflow_patch(0,'Join pore widths with the measured gas table',changes)
        assert proposal.get('applied') and not session._waiting_for_user_input
        assert session.goal_contract.gases == ['CH4']
        assert not session.goal_contract.guard_tool_call('run_gcmc_batch',{'gases':['CH4']})[0]
    finally:
        clear_context()


@pytest.mark.parametrize('variant', ['new_gas','rerun','extra_method','negative','unapproved','nonlocal',
    'wrong_header','header_only','missing','outside','symlink','extra_job','changed_source','unlinked',
    'quoted','paused','ambiguous','different_table','wrong_step','scope_change','different_source'])
def test_uncertain_or_mixed_dispatch_keeps_normal_negotiation(tmp_path, variant):
    root = tmp_path / 'owned';root.mkdir()
    nodes = inputs(root)
    pore, join = nodes
    file=root/'uptake.csv'
    args = join['arguments']
    q=QUESTION
    if variant=='new_gas':q+='并计算 CO2 吸附。'
    if variant=='rerun':q+='再算甲烷。'
    if variant=='extra_method':q+='同时跑 GCMC。'
    if variant=='negative':q='不要直接执行。'+q
    if variant=='unapproved':q=q.replace('请直接执行。','')
    if variant=='nonlocal':args['network_access']=True
    if variant=='wrong_header':file.write_text('material,CO2_loading\nX,1.2\n')
    if variant=='header_only':file.write_text('material,CH4_loading\n')
    if variant=='missing':file.rename(root/'other.csv')
    if variant=='outside':args['input_files'][1]['path']=str(file.rename(root.parent/file.name))
    if variant=='symlink':file.symlink_to(file.rename(root.parent/file.name))
    if variant=='extra_job':nodes.append(dict(pore,step_id='other'))
    if variant=='changed_source':args['input_files'][0]['path']=str(file)
    if variant=='unlinked':join['depends_on']=[]
    if variant=='quoted':q=q.replace('已有 GCMC','“已有 GCMC”')
    if variant=='paused':q+='等我确认。'
    if variant=='ambiguous':q=q.replace('已有','待计算的')
    if variant=='different_table':q=q.replace('uptake.csv','new_uptake.csv')
    if variant=='wrong_step':pore['tool']='run_cdft'
    if variant=='different_source':q=q.replace('用 Zeo++ 计算孔口','只处理已有数据')
    goal=GoalContract.from_user_message(q)
    if variant=='scope_change':goal.version+=1
    assert not supplied_gas_join(goal,nodes,root)


@pytest.mark.parametrize('ending', ['无需集群作业。', '不用新的集群任务。', '不需要 Slurm 作业。', 'No cluster jobs.'])
def test_offline_table_request_never_authorizes_a_cluster_submission(ending):
    goal=GoalContract.from_user_message('请直接在隔离沙盒实际计算，审计甲烷 cDFT 结果，交付逐条件 CSV。'+ending)
    assert goal.execution_mode == 'prepare_only' and not goal.execution_authorized
    assert not goal.guard_tool_call('run_cdft', {'action':'pipeline'})[0]
    assert goal.guard_tool_call('run_analysis_sandbox', {'network_access':False})[0]
    assert GoalContract.from_user_message('只读检查既有结果。'+ending).execution_mode == 'read_only'


def test_declared_native_and_join_readbacks_do_not_create_gas_jobs(tmp_path):
    nodes=inputs(tmp_path)
    pore, join = nodes
    for n in [pore,join]:
        nodes.append(dict(step_id='check_'+n['step_id'],tool='read_file',depends_on=[n['step_id']],
                          arguments=dict(path=n['expected_outputs'][0]),expected_outputs=[]))
    join['depends_on'].append('check_pores')
    goal=GoalContract.from_user_message(QUESTION)
    assert supplied_gas_join(goal,nodes,tmp_path)
    nodes[-1]['arguments']['path'] = str(tmp_path/'unrelated.csv')
    assert not supplied_gas_join(goal,nodes,tmp_path)


def test_edit_keeps_supplied_table_and_untouched_checks_bound_to_original_attempt(tmp_path):
    import copy
    from agents.csv_export_edit import pending_table_extension
    from agents.workflow_patch import execution_contract
    root = tmp_path / 'runs/u/c'
    root.mkdir(parents=True)
    nodes = inputs(root)
    pore, join = nodes
    original = """import csv
with open('/inputs/data.csv') as f:
    reader=csv.DictReader(f)
    fields=reader.fieldnames
    rows=list(reader)
with open('/inputs/pores.csv') as f:
    geometry={r['material']:r['area'] for r in csv.DictReader(f)}
for row in rows:
    row.update(area=geometry[row['material']])
with open('/output/joined.csv','w') as f:
    writer=csv.DictWriter(f, fieldnames=fields+['area'])
    writer.writeheader()
    writer.writerows(rows)
"""
    join['arguments']['script'] = original
    join['arguments']['declared_outputs'][0].update(required_columns=['material','CH4_loading_mol_kg','area'])
    for n in (pore,join):
        nodes.append(dict(step_id='check_'+n['step_id'],tool='read_file',depends_on=[n['step_id']],
                          arguments=dict(path=n['expected_outputs'][0]),expected_outputs=[],
                          input_bindings={'path':dict(step_id=n['step_id'],output_index=0)}))
    join['depends_on'].append('check_pores')
    goal = GoalContract.from_user_message(QUESTION)
    goal.approved_plan_version = 1
    for n in nodes:
        n['status']='pending'
    goal.approved_nodes = copy.deepcopy(nodes)
    runtime = dict(username='u',conv_id='c',plan_version=1,status='active',
                   nodes={n['step_id']:dict(status='pending',contract=execution_contract(n)) for n in nodes})
    runtime['nodes']['pores'].update(status='waiting_jobs',token='original')
    edit = copy.deepcopy(join)
    edit['arguments']['declared_outputs'][0]['required_columns'].append('specific')
    edit['arguments']['script'] = original.replace("fields+['area']", "fields+['area','specific']").replace(
        'with open(\'/output/', "    row['specific']=float(row['CH4_loading_mol_kg'])/float(row['area'])\nwith open('/output/")
    changes=[dict(node=edit,step_id='join',operation='upsert')]
    def receipt():
        return pending_table_extension(nodes,changes,goal,runtime,'请继续在结果表添加 specific 列，说明能否支持选择性结论。')
    initial=receipt()
    assert initial
    (root/'uptake.csv').write_text('material,CH4_loading_mol_kg\nX,0.8\n')
    assert receipt() != initial
    runtime['nodes']['check_join']['token']='started'
    assert receipt() is None
    runtime['nodes']['check_join'].pop('token')
    changes[0]['node']['arguments']['network_access']=True
    assert receipt() is None


@pytest.mark.parametrize('use_path', [True, False])
@pytest.mark.parametrize('mutation', ['none','unknown','callback','default','write','shadow','extra'])
def test_read_only_table_helper_requires_exact_literal_calls(mutation, use_path):
    from agents.csv_export_edit import _table_labels
    text="""import csv
def load(path, key):
    with open(path) as source:
        return [r[key] for r in csv.DictReader(source)]
a=load('/inputs/data.csv','c')
b=load('/inputs/pores.csv','d')
with open('/output/joined.csv','w') as f:
    csv.writer(f).writerows(zip(a,b))
"""
    if mutation=='unknown': text=text.replace("'/inputs/data.csv'", "dynamic()")
    if mutation=='callback': text+='callback=load\n'
    if mutation=='default': text=text.replace('path, key','path="x", key="y"')
    if mutation=='write': text=text.replace('open(path)',"open(path, 'w')")
    if mutation=='shadow': text=text.replace('    with open(path)',"    path='/inputs/data.csv'\n    with open(path)")
    if mutation=='extra': text+="load('/inputs/foreign.csv','f')\n"
    if use_path:
        text = 'from pathlib import Path\n' + text.replace('open(path)', 'Path(path).open()').replace(
            "open(path, 'w')", "Path(path).open('w')")
    args=dict(script=text,input_files=[dict(format='csv')],declared_outputs=[dict(format='csv')])
    params=(args,{'/inputs/data.csv','/inputs/pores.csv'},{'/output/joined.csv'})
    if mutation=='none':_table_labels(*params)
    else:
        with pytest.raises(ValueError):_table_labels(*params)


@pytest.mark.parametrize("change", ["preserved", "changed_body", "changed_call", "extra_io"])
def test_unchanged_table_reader_may_retain_read_only_diagnostics(change):
    import copy
    from agents.csv_export_edit import _table_delta
    script = """import csv
def load(path, required):
    with open(path) as f:
        reader = csv.DictReader(f)
        if not required.union({'kind'}).issubset(reader.fieldnames):
            raise ValueError(f'Bad header at {reader.line_num}')
        return list(reader)
rows = load('/inputs/table.csv', {'value'})
with open('/output/data.csv','w') as f:
    w = csv.DictWriter(f, fieldnames=['kind','value'])
    w.writeheader()
    w.writerows(rows)
"""
    before = dict(script=script, input_files=[dict(input_id='table',format='csv')],
                  declared_outputs=[dict(name='data.csv',format='csv',required_columns=['kind','value'])])
    after = copy.deepcopy(before)
    after['declared_outputs'][0]['required_columns'].append('squared')
    new = script.replace("['kind','value']", "['kind','value','squared']").replace(
        "    w.writerows(rows)", "    for r in rows:\n        w.writerow(dict(r, squared=float(r['value'])**2))")
    if change == 'changed_body':new = new.replace("Bad header","Unexpected")
    if change == 'changed_call':new = new.replace("{'value'}", "{'other'}")
    if change == 'extra_io':new += "open('/output/other.csv','w')"
    after['script'] = new
    if change == 'preserved':
        assert _table_delta(before, after, 'squared')
    else:
        with pytest.raises(ValueError):
            _table_delta(before, after, 'squared')
