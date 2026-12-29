"""Reconcile only a user-requested, unstarted export, never unrelated code."""
import copy

import pytest

from agents.goal_contract import GoalContract
from agents.requested_parameters import requested_parameter_patch
from agents.csv_export_edit import additional_csv_patch

SCRIPT = """import csv
rows = []
for item in data:
    rows.append((item['name'], item['amount'], item['score']))
rows.sort(key=lambda row: row[2], reverse=True)
with open('/output/data.csv', 'w') as target:
    writer = csv.writer(target)
    writer.writerow(('name', 'amount', 'score'))
    writer.writerows(rows)
"""
REQUEST = "只修改 CSV 导出，按 amount 降序，保留前 2 条，请直接继续。"


def test_append_csv_uses_completed_source_without_replacing_report(tmp_path):
    original, change, goal = example()
    original['step_id'] = 'pdf'
    goal.approved_nodes = [copy.deepcopy(original)]
    runtime = {'nodes': {'pdf': {'status': 'succeeded', 'token': 'original'}}}
    args = change['node']['arguments']
    args['output_dir'] = str(tmp_path / 'export')
    change['node']['expected_outputs'] = [str(tmp_path / 'export/artifacts/data.csv')]
    change['node']['depends_on'] = ['pdf']
    text = '请另外给我一份 CSV。保留原 PDF，直接执行。'
    assert additional_csv_patch([original], [change], goal, runtime, text) == {
        'source_step': 'pdf', 'source_token': 'original'}
    runtime['nodes']['pdf']['status'] = 'running'
    assert additional_csv_patch([original], [change], goal, runtime, text) is None
    runtime['nodes']['pdf']['status'] = 'succeeded'
    args['network_access'] = True
    assert additional_csv_patch([original], [change], goal, runtime, text) is None


def example():
    original = dict(step_id="export", agent="analyst", tool="run_analysis_sandbox", depends_on=["source"],
        status="pending", arguments=dict(script=SCRIPT, input_files=[{"path": "/work/source.json"}],
            output_dir="/work/new", network_access=False,
            declared_outputs=[dict(name="data.csv", format="csv", required_columns=["name","amount","score"])]),
        expected_outputs=["/work/new/artifacts/data.csv"])
    goal = GoalContract.from_user_message("直接执行数据筛选并导出CSV")
    goal.approved_nodes = [copy.deepcopy(original)]
    goal.execution_authorized = True
    goal.execution_mode = "workflow"
    goal.requires_plan_approval = False
    node = copy.deepcopy(original)
    node["arguments"]["script"] = SCRIPT.replace("row[2]", "row[1]").replace("writerows(rows)", "writerows(rows[:2])")
    return original, dict(operation="upsert", step_id="export", node=node), goal


@pytest.mark.parametrize("message", [REQUEST, "Sort CSV by amount descending, export top 2 and continue now."])
def test_csv_adjustment_is_tied_to_the_exact_approved_script_and_current_message(message):
    original, edit, goal = example()
    proof = requested_parameter_patch([original], [edit], goal, current_message=message)
    change, = proof["changes"]
    assert change["goal_field"] == "csv_order_limit"
    assert change["before"]["column"] == "score"
    assert change["after"]["column"] == "amount" and change["after"]["limit"] == 2
    assert original["arguments"]["script"] == SCRIPT
    assert "rows[:2]" in edit["node"]["arguments"]["script"]


@pytest.mark.parametrize("message", [
    None, "请直接继续", "按 amount 降序导出前2条", REQUEST + "暂停等确认。", "不要" + REQUEST,
    REQUEST.replace("降序", "升序"), REQUEST.replace("amount", "score"), REQUEST.replace("2", "3"),
    REQUEST + "或前 5 条", REQUEST + "按 score 升序", REQUEST + "可以吗？",
])
def test_ambiguous_or_different_request_does_not_grant_an_edit(message):
    old, change, goal = example()
    assert not requested_parameter_patch([old], [change], goal, current_message=message)


@pytest.mark.parametrize("mutation", [
    "formula", "extra_call", "input", "network", "limit", "columns", "running", "job", "downstream",
    "approval", "paused", "new_output", "changed_goal", "other_node", "sliced", "key_call",
])
def test_unrelated_changes_stay_in_normal_negotiation(mutation):
    old, change, goal = example()
    steps = [old]
    args = change["node"]["arguments"]
    if mutation == "formula":
        args["script"] = args["script"].replace("item['amount']", "item['amount'] + 1")
    elif mutation == "extra_call":
        args["script"] = "print('other')\n" + args["script"]
    elif mutation == "input":
        args["input_files"][0]["path"] = "/work/another.json"
    elif mutation == "network":
        args["network_access"] = True
    elif mutation == "limit":
        args["script"] = args["script"].replace("[:2]", "[:3]")
    elif mutation == "columns":
        args["declared_outputs"][0]["required_columns"].reverse()
    elif mutation == "running":
        old["status"] = "running"
    elif mutation == "job":
        old["job_ids"] = ["42"]
    elif mutation == "downstream":
        steps.append(dict(step_id="other", depends_on=["export"]))
    elif mutation == "approval":
        goal.requires_plan_approval = True
    elif mutation == "paused":
        goal.execution_authorized = False
    elif mutation == "new_output":
        args["output_dir"] = "/work/new2"
    elif mutation == "changed_goal":
        goal.approved_nodes[0]["arguments"]["script"] = "pass"
    elif mutation == "other_node":
        change["node"]["step_id"] = "different"
    elif mutation == "sliced":
        args["script"] = args["script"].replace("[:2]", "[1:2]")
    elif mutation == "key_call":
        args["script"] = args["script"].replace("row[1]", "f(row[1])")
    assert not requested_parameter_patch(steps, [change], goal, current_message=REQUEST)


def test_replacing_withdrawn_export_target_advances_goal_without_changing_science():
    _, _, goal = example()
    goal.approved_plan_version = 1
    goal.gases = ["C2H4", "C2H6"]
    goal.parameters = {"temperature_K":298}
    assert goal.apply_user_message("CSV 改为按 score 降序，导出前 2 条，直接继续。")
    before = goal.version
    approved = copy.deepcopy(goal.approved_nodes)
    update = "撤回旧提案，保留原作业。只修改 CSV 导出，按 amount 降序，保留前 3 条，直接继续。"
    assert goal.apply_user_message(update)
    assert goal.active_goal == update and goal.version == before + 1
    assert goal.directives[-1] == update and goal.approved_nodes == approved
    assert goal.approved_plan_version == 1 and goal.parameters == {"temperature_K":298}
    assert goal.gases == ["C2H4", "C2H6"]
    assert not goal.apply_user_message("继续原来的任务，保持原参数。")
    assert goal.active_goal == update
    assert not goal.apply_user_message("CSV 按 amount 降序，保留前 3 条，可以直接继续吗？")
    assert goal.active_goal == update


def _table_edit(tmp_path):
    from types import SimpleNamespace
    script = """import csv
with open('/inputs/source.csv') as f:
    vals = [float(r['value']) for r in csv.DictReader(f)]
with open('/output/out.csv', 'w') as f:
    w = csv.writer(f)
    w.writerow(['key', 'value'])
    w.writerow(['low', min(vals)])
    w.writerow(['high', max(vals)])
"""
    d = str(tmp_path / 'export')
    args = dict(script=script, network_access=False,
                input_files=[dict(format='csv', path='/x/source.csv', input_id='source')],
                output_dir=d, declared_outputs=[dict(name='out.csv', format='csv',
                                                      required_columns=['key', 'value'], min_rows=2)])
    before = dict(tool='run_analysis_sandbox', agent='analyst', step_id='report', depends_on=['calc'],
                  status='pending', expected_outputs=[d + '/artifacts/out.csv'], arguments=args)
    after = copy.deepcopy(before)
    after['arguments']['script'] += "    w.writerow(['spread', max(vals)-min(vals)])\n"
    after['arguments']['declared_outputs'][0]['min_rows'] = 3
    producer = dict(step_id='calc', tool='calculator', expected_outputs=['/x/source.csv'])
    goal = SimpleNamespace(execution_authorized=True, execution_mode='workflow',
                           approved_nodes=[producer, before], approved_plan_version=1)
    rt = dict(plan_version=1, status='active', nodes={
        'calc': dict(status='waiting_jobs', token='attempt1', contract=producer),
        'report': dict(contract=before, status='pending')})
    return [producer, before], [dict(operation='upsert', step_id='report', node=after)], goal, rt


_TABLE_REQUEST = '请继续，保留已提交的作业，不重算。在同一结果表额外增加 spread 指标。'


@pytest.mark.parametrize('mutation', [
    'network', 'source', 'changed_scope', 'new_output', 'weaker', 'started', 'downstream',
    'uncertain', 'paused', 'unchanged', 'wrong_label', 'no_extension', 'no_token', 'unapproved_source',
    'wrong_script_input', 'write_extra', 'dynamic_code', 'append', 'network_zero', 'altered_source_units',
    'malformed', 'started_before', 'file_exists', 'not_table', 'altered_producer', 'removed_column', 'replaced_row', 'log_only', 'unrequested_fields',
])
def test_offline_pending_metric_addition_is_scoped(tmp_path, mutation):
    from agents.csv_export_edit import pending_table_extension
    steps, changes, goal, rt = _table_edit(tmp_path)
    args = changes[0]['node']['arguments']
    source = args['input_files'][0]
    output = args['declared_outputs'][0]
    if mutation == 'network':
        args['network_access'] = True
    elif mutation == 'network_zero':
        args['network_access'] = 0
    elif mutation == 'source':
        source['path'] = '/x/foreign.csv'
    elif mutation == 'new_output':
        args['output_dir'] = str(tmp_path / 'other')
    elif mutation == 'weaker':
        output['min_rows'] = 1
    elif mutation == 'started':
        rt['nodes']['report']['token'] = 'busy'
    elif mutation == 'started_before':
        steps[1]['status'] = 'running'
    elif mutation == 'downstream':
        rt['nodes']['reader'] = dict(contract=dict(depends_on=['report']))
    elif mutation == 'uncertain':
        rt['nodes']['calc']['status'] = 'uncertain'
    elif mutation == 'paused':
        rt['user_paused'] = True
    elif mutation == 'changed_scope':
        goal.approved_plan_version = 2
    elif mutation == 'unchanged':
        args['script'] = steps[1]['arguments']['script']
    elif mutation == 'wrong_label':
        args['script'] = args['script'].replace('spread', 'unrelated')
    elif mutation == 'no_extension':
        output['min_rows'] = 2
    elif mutation == 'no_token':
        rt['nodes']['calc'].pop('token')
    elif mutation == 'unapproved_source':
        steps[0]['expected_outputs'] = ['/another/file.csv']
    elif mutation == 'wrong_script_input':
        args['script'] = args['script'].replace('source.csv', 'other.csv')
    elif mutation == 'write_extra':
        args['script'] += "open('/output/other.csv', 'w')"
    elif mutation == 'dynamic_code':
        args['script'] += "eval('1')"
    elif mutation == 'append':
        args['script'] = args['script'].replace("'w'", "'a'")
    elif mutation == 'altered_source_units':
        source['units'] = {'spread': 'm'}
    elif mutation == 'malformed':
        args['input_files'] = None
    elif mutation == 'file_exists':
        (tmp_path / 'export').mkdir()
    elif mutation == 'not_table':
        args['script'] = "print('spread')"
    elif mutation == 'altered_producer':
        rt['nodes']['calc']['contract'] = dict(steps[0], tool='different')
    elif mutation == 'removed_column':
        output['required_columns'].remove('key')
    elif mutation == 'replaced_row':
        args['script'] = args['script'].replace("'high'", "'changed'")
    elif mutation == 'log_only':
        args['script'] = steps[1]['arguments']['script'] + "print('spread')"
    elif mutation == 'unrequested_fields':
        output['required_columns'].extend(['spread', 'another'])
    assert pending_table_extension(steps, changes, goal, rt, _TABLE_REQUEST) is None


@pytest.mark.parametrize('message', [
    '不要继续在结果表追加 spread 指标', '如果继续在结果表追加 spread 指标',
    '继续在结果表追加 spread 指标？', '请继续，暂缓在结果表增加 spread 指标',
    '示例：继续在结果表增加 spread 指标', '继续，补充要求：结果表保持原状',
    'Continue but do not add spread metric to the table.',
])
def test_table_extension_requires_positive_request(tmp_path, message):
    from agents.csv_export_edit import pending_table_extension
    assert pending_table_extension(*_table_edit(tmp_path), message) is None


@pytest.mark.parametrize('message', [_TABLE_REQUEST, 'Continue and add the spread metric to the table.'])
def test_table_extension_binds_original_compute_attempt(tmp_path, message):
    from agents.csv_export_edit import pending_table_extension
    edit = _table_edit(tmp_path)
    snapshot = copy.deepcopy(edit)
    receipt = pending_table_extension(*edit, message)
    assert receipt and edit == snapshot
    calc = edit[3]['nodes']['calc']
    calc['status'] = 'succeeded'
    assert pending_table_extension(*edit, message) == receipt
    calc['token'] = 'attempt2'
    assert pending_table_extension(*edit, message) != receipt


def test_table_extension_can_add_column_preserving_rows(tmp_path):
    from agents.csv_export_edit import pending_table_extension
    edit = _table_edit(tmp_path)
    args = edit[1][0]['node']['arguments']
    args['script'] = edit[0][1]['arguments']['script'].replace("'key', 'value'", "'key', 'value', 'spread'")
    args['script'] = args['script'].replace('min(vals)]', 'min(vals), max(vals)-min(vals)]').replace(
        "'high', max(vals)]", "'high', max(vals), max(vals)-min(vals)]")
    args['declared_outputs'][0].update(min_rows=2, required_columns=['key', 'value', 'spread'])
    assert pending_table_extension(*edit, '继续原计算，禁止重复提交。请在同一结果表增加 spread 列。')


def test_table_extension_keeps_json_summary_schema(tmp_path):
    from agents.csv_export_edit import pending_table_extension
    edit = _table_edit(tmp_path)
    before, after = edit[0][1], edit[1][0]['node']
    for node in (before, after):
        args = node['arguments']
        args['script'] += """import json
with open('/output/meta.json', 'w') as f:
    json.dump({'low': min(vals)}, f)
"""
        args['declared_outputs'].append(dict(name='meta.json', format='json', json_schema={
            'type': 'object', 'properties': {'low': {'type': 'number'}}, 'required': ['low']}))
        node['expected_outputs'].append(args['output_dir'] + '/artifacts/meta.json')
    assert pending_table_extension(*edit, _TABLE_REQUEST)
    schema = after['arguments']['declared_outputs'][1]['json_schema']
    schema['properties']['spread'] = {'type': 'number'}
    schema['required'].append('spread')
    after['arguments']['script'] = after['arguments']['script'].replace(
        "'low': min(vals)", "'low': min(vals), 'spread': max(vals)-min(vals)")
    assert pending_table_extension(*edit, _TABLE_REQUEST)
    schema['properties']['low'] = {'type': 'string'}
    assert pending_table_extension(*edit, _TABLE_REQUEST) is None


def test_readonly_decimal_formatting_and_path_names_do_not_block_metric(tmp_path):
    from agents.csv_export_edit import pending_table_extension
    edit=_table_edit(tmp_path)
    args=edit[1][0]['node']['arguments']
    args['script'] += """from decimal import Decimal
from pathlib import Path
value = Decimal('2.30')
digits = len(value.as_tuple().digits)
assert value.is_finite() and not value.is_zero()
name = Path('data.csv').name.removesuffix('.csv')
"""
    assert pending_table_extension(*edit,_TABLE_REQUEST)
