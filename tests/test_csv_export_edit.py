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
