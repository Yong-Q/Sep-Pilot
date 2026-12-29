import json
from types import SimpleNamespace
from pathlib import Path
import pytest
from agents.config import AgentConfig
from agents.goal_contract import GoalContract
from agents.session import Session
from agents.sandbox_planning_contract import obvious_sandbox_path_issues
from agents.workflow_compiler import compile_dataflow_bindings
from agents.workflow_patch import WorkflowContractError
from agents.registry import _build_default_registry

@pytest.mark.parametrize('script',[
 "from pathlib import Path\nout=Path('/output/artifacts')\nout.mkdir()",
 "source='/home/example/private.csv'\nwith open(source) as f: f.read()",
 "from pathlib import Path\nPath('/private/file').read_text()",
])
def test_obviously_unavailable_file_operations_are_explained(script):
 assert obvious_sandbox_path_issues(script)

@pytest.mark.parametrize('script',[
 "from pathlib import Path\nPath('/inputs/I1.csv').read_text();Path('/output/result.json').write_text('{}')",
 "from pathlib import Path\nassert not Path('/home/other').exists()",
 "from pathlib import Path\ntry:\n Path('/home/other/x').write_text('probe')\nexcept OSError: pass",
 "message='The host path /home/example is not accessible'\nprint(message)",
 "source='/home/example/data'\nsource='/inputs/data'\nopen(source).read()",
 "from pathlib import Path\nPath('/usr/share/data.txt').read_text()",
])
def test_advisory_lint_does_not_block_safe_or_nonoperational_text(script):
 assert not obvious_sandbox_path_issues(script)


def test_compiler_rejects_only_known_invalid_paths_with_generic_feedback(tmp_path):
 root=tmp_path/'runs/u/c';out=root/'analysis';source=root/'input.csv'
 node={'step_id':'data','agent':'analyst','tool':'run_analysis_sandbox','arguments':{
  'script':"from pathlib import Path\nout=Path('/output/artifacts')\nout.mkdir()",'input_files':[{'path':str(source),'input_id':'I1','format':'csv'}],
  'output_dir':str(out),'declared_outputs':[{'name':'result.json','format':'json'}]},'depends_on':[],
  'expected_outputs':[str(out/'artifacts/result.json')]}
 changes=[{'operation':'upsert','step_id':'data','node':node}]
 with pytest.raises(WorkflowContractError,match='unavailable') as error:
  compile_dataflow_bindings(changes,_build_default_registry(),tmp_path,root)
 assert error.value.details['error_kind']=='workflow_contract' and error.value.details['contract_code']=='sandbox_script_path'
 assert error.value.details['executed'] is False and '/inputs' in error.value.details['next_action']
 node['arguments']['script']="from pathlib import Path\nPath('/output/result.json').write_text('{}')"
 assert compile_dataflow_bindings(changes,_build_default_registry(),tmp_path,root)


def test_planner_actual_provider_request_receives_current_registered_contract(tmp_path,monkeypatch):
 from agents import codex_provider
 from agents.defns import ORCHESTRATOR,ANALYST
 seen=[]
 def fake_provider(**kwargs):
  seen.append(kwargs['system']);return SimpleNamespace(content=[SimpleNamespace(type='text',text='ready')],stop_reason='end_turn')
 monkeypatch.setattr(codex_provider,'call_codex_model',fake_provider)
 session=Session(config=AgentConfig(model_provider='codex_cli',project_root=tmp_path))
 session.goal_contract=GoalContract.from_user_message('请在隔离环境自主分析已有数据')
 session.messages=[{'role':'user','content':'请在隔离环境自主分析已有数据'}]
 session._call_api(ORCHESTRATOR)
 payload=seen[-1].split('[CURRENT SANDBOX DATA CONTRACT]\n')[1].split('\n',1)[0];contract=json.loads(payload)
 assert contract['tool']==session.registry.get('run_analysis_sandbox').to_claude_schema()
 assert 'json_pointer' in contract['input_bindings_schema']['additionalProperties']['properties']
 assert 'not an execution grant' in contract['scope']
 assert 'network_access=false' in contract['table_guidance']
 session._call_api(ANALYST);assert '[CURRENT SANDBOX DATA CONTRACT]' not in seen[-1]
 session.goal_contract=GoalContract.from_user_message('查看现有数据');session._call_api(ORCHESTRATOR)
 assert '[CURRENT SANDBOX DATA CONTRACT]' not in seen[-1]


def test_dependent_conversion_requires_explicit_data_binding(tmp_path):
 from tests.test_data_sandbox import scalar_nodes
 root=tmp_path/'runs/tester/data-scalar';producer,consumer=scalar_nodes(root)
 consumer['input_bindings']={};consumer['arguments']['value']=12.0
 changes=[{'operation':'upsert','step_id':x['step_id'],'node':x}for x in (producer,consumer)]
 with pytest.raises(WorkflowContractError,match='unbound literal') as error:
  compile_dataflow_bindings(changes,_build_default_registry(),tmp_path,root)
 assert error.value.details['contract_code']=='sandbox_literal_conversion' and error.value.details['executed'] is False
 # A truly independent conversion of an explicit user value remains valid.
 consumer['depends_on']=[]
 assert compile_dataflow_bindings(changes,_build_default_registry(),tmp_path,root)
 # An approved JSON Pointer represents the data dependency without guessing.
 producer,consumer=scalar_nodes(root)
 changes=[{'operation':'upsert','step_id':x['step_id'],'node':x}for x in (producer,consumer)]
 result=compile_dataflow_bindings(changes,_build_default_registry(),tmp_path,root)
 assert result[1]['node']['input_bindings']['value']['json_pointer']=='/mean'


@pytest.mark.parametrize("script", [
    "open('/inputs/old.csv').read()",
    "src='/inputs/old.csv'\nwith open(src, newline='') as f: rows=list(f)",
    "from pathlib import Path\nsrc=Path('/inputs')/'old.csv'\nrows=src.read_text()",
    "from pathlib import Path\nwith Path('/inputs/old.csv').open('r') as f: pass",
    "table=pd.read_csv('/inputs/old.csv')",
])
def test_missing_input_alias_reports_mounted_path(script):
    from agents.sandbox_planning_contract import sandbox_input_path_issues
    problems = sandbox_input_path_issues(script, [dict(input_id='actual',format='csv',path='/host/old.csv')])
    assert len(problems) == 1 and '/inputs/actual.csv' in problems[0] and '/host' not in problems[0]


@pytest.mark.parametrize("script", [
    "open('/inputs/actual.csv').read()",
    "open('/inputs/audit.json').read()",
    "open('/inputs/guidance0.md').read()",
    "open('/inputs/input1.log').read()",
    "name='/inputs/old.csv'\nname='/inputs/actual.csv'\nopen(name)",
    "if exists: open('/inputs/optional.csv')",
    "try:\n open('/inputs/optional.csv')\nexcept FileNotFoundError: pass",
    "def probe():\n return open('/inputs/optional.csv')",
    "text='open(/inputs/old.csv)'",
    "open('/output/new.csv','w')",
    "data = open('/inputs/optional.csv') if use_optional else 'none'",
])
def test_input_path_lint_leaves_runtime_metadata_and_optional_reads(script):
    from agents.sandbox_planning_contract import sandbox_input_path_issues
    assert not sandbox_input_path_issues(script, [dict(input_id='actual',format='csv',path='/host/x.csv'),
                                                  dict(path='/host/output.dat',format='text')])


def test_local_table_planning_hints_only_for_relevant_lead_tasks():
    from agents.sandbox_planning_contract import current_sandbox_contract
    registry = _build_default_registry()
    goal = GoalContract.from_user_message('比较两组测量并交付CSV结果')
    before = goal.to_dict()
    hint = current_sandbox_contract(registry, goal, 'lead-orchestrator')
    assert 'network_access=false' in hint and 'fresh absolute output_dir' in hint
    assert 'preserve input_files' in hint and 'Do not resubmit' in hint
    assert 'CURRENT SANDBOX DATA CONTRACT' not in hint
    assert goal.to_dict() == before
    assert not current_sandbox_contract(registry, goal, 'analyst')
    assert not current_sandbox_contract(registry, GoalContract.from_user_message('查看现有数据'), 'lead-orchestrator')


def test_planned_pore_headers_are_shared_with_writer_before_job_launch(tmp_path, monkeypatch):
 import sys
 from agents.registry import _load_sdk_zeopp
 monkeypatch.setitem(sys.modules,'tools.zeopp',SimpleNamespace())
 adapter=_load_sdk_zeopp()
 PORE_COLUMNS, _COLLECT_CSV_PY = adapter.PORE_COLUMNS, adapter._COLLECT_CSV_PY
 assert ','.join(PORE_COLUMNS) in _COLLECT_CSV_PY
 root=tmp_path/'runs/u/c'
 source=str(root/'pores.csv')
 upstream=dict(step_id='pore',agent='analyst',tool='run_pore_analysis',depends_on=[],
               arguments=dict(cif_dir=str(root),output_csv=source),expected_outputs=[source])
 data=dict(step_id='data',agent='analyst',tool='run_analysis_sandbox',depends_on=['pore'],
           arguments=dict(script="open('/inputs/pore.csv').read()",input_files=[
               dict(path=source,input_id='pore',format='csv',units={'df':'angstrom'})],
               output_dir=str(root/'out'),declared_outputs=[dict(name='data.txt',format='txt')]),
           expected_outputs=[str(root/'out/artifacts/data.txt')])
 changes=[dict(operation='upsert',step_id='data',node=data)]
 with pytest.raises(WorkflowContractError,match='unknown producer') as exc:
  compile_dataflow_bindings(changes,_build_default_registry(),tmp_path,root,[upstream])
 assert 'df_A' in exc.value.details['columns'] and not Path(source).exists()
 data['arguments']['input_files'][0]['units']={'df_A':'angstrom'}
 compile_dataflow_bindings(changes,_build_default_registry(),tmp_path,root,[upstream])
