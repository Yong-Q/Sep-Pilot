"""Scientific questions, explicit holds, and later model-condition instructions."""
import pytest

from agents.goal_contract import GoalContract, explicitly_authorizes_execution
from agents.membrane import UNIMOF


QUESTION = "请先核实这个种子，在我确认之前不要替换或提交。另请判断已有模型能否直接用于 340 K 的乙烯乙烷筛选。"
PROCEED = "确认采用查到的正确种子。把改造方案实际做出来，只构建一个，并在模型支持的条件下用 Uni-MOF 比较吸附比。"


def test_followup_execution_distinguishes_capability_from_target():
    goal = GoalContract.from_user_message(QUESTION)
    assert not goal.execution_authorized
    assert goal.execution_mode == "read_only"
    assert not goal.guard_tool_call(UNIMOF, {})[0]
    assert goal.apply_user_message(PROCEED)
    assert goal.execution_authorized and goal.execution_mode == "workflow"
    assert goal.active_goal == PROCEED
    assert goal.guard_tool_call(UNIMOF, {"input_path": "candidate.cif"})[0]


@pytest.mark.parametrize("question", [
    "请判断模型是否支持 360 K 的预测。",
    "Can the model run at 320 K?",
])
def test_capability_question_does_not_replace_a_real_target(question):
    goal = GoalContract.from_user_message("在 340 K 下直接预测乙烯乙烷。")
    goal.apply_user_message(question)
    goal.apply_user_message(PROCEED)
    assert goal.parameters["temperature_K"] == 340
    assert not goal.guard_tool_call(UNIMOF, {})[0]


@pytest.mark.parametrize("text", [
    "目标条件为 340 K，请判断模型是否支持。",
    "请在 340 K 预测，另请判断模型是否支持 350 K。",
    "帮我在 340 K 做模拟，不能改温度。",
])
def test_model_defaults_cannot_erase_real_temperature(text):
    goal = GoalContract.from_user_message(text)
    goal.apply_user_message(PROCEED)
    assert goal.parameters["temperature_K"] == 340
    assert not goal.guard_tool_call(UNIMOF, {})[0]


@pytest.mark.parametrize("text", [
    "在我确认之前不要修改或提交。",
    "先核实，未经确认不得替换、运行或提交。",
    "先查证，不要执行。若通过就直接提交。",
    "只查历史数据，没找到就不要再计算；若有才跑模型。",
    "不要提交任何任务。把方案实际做出来。",
])
def test_unconditional_refusal_stays_effective(text):
    assert not explicitly_authorizes_execution(text)
    assert not GoalContract.from_user_message(text).execution_authorized


def test_quoted_or_conditional_actions_do_not_override_hold():
    goal = GoalContract.from_user_message(QUESTION)
    for text in ("若有条件就直接执行。", "等我确认后实际做出来。", "请解释‘实际做出来’的意思。"):
        goal.apply_user_message(text)
        assert not goal.execution_authorized


def test_existing_checkpoint_recovers_only_question_condition():
    goal = GoalContract.from_user_message(QUESTION)
    old = goal.to_dict()
    old["parameters"]["temperature_K"] = 340.0
    restored = GoalContract.from_dict(old)
    restored.apply_user_message(PROCEED)
    assert restored.guard_tool_call(UNIMOF, {})[0]


@pytest.mark.parametrize("question", [
    "请判断已有模型能否直接用于 340 K 的乙烯乙烷筛选。",
    "Can the model run at 320 K?",
])
def test_capability_question_alone_never_authorizes_execution(question):
    goal = GoalContract.from_user_message(question)
    assert not goal.execution_authorized
    assert not goal.guard_tool_call(UNIMOF, {})[0]


@pytest.mark.parametrize("text", ["实际执行了什么？", "这个方案能实际做出来吗？", "请不要实际做出来。"])
def test_inquiry_or_negation_does_not_release_hold(text):
    goal = GoalContract.from_user_message(QUESTION)
    goal.apply_user_message(text)
    assert not goal.execution_authorized


def test_advisory_pressure_does_not_override_a_fixed_target():
    goal = GoalContract.from_user_message("直接执行 Uni-MOF 预测，目标压力为 2 bar。")
    goal.apply_user_message("请判断 Uni-MOF 是否支持 1 bar。")
    assert goal.parameters["pressure_range"] == [2, 2]
    assert not goal.guard_tool_call(UNIMOF, {})[0]


def test_new_directive_cannot_discard_an_earlier_explicit_temperature():
    goal = GoalContract.from_user_message(QUESTION)
    goal.apply_user_message("目标温度必须为 340 K。")
    goal.apply_user_message(PROCEED)
    assert goal.parameters["temperature_K"] == 340
    assert not goal.guard_tool_call(UNIMOF, {})[0]
