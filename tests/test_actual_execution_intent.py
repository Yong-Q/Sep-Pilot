"""Direct user mandates should survive equivalent natural command forms."""
import pytest

from agents.goal_contract import GoalContract, explicitly_authorizes_execution


@pytest.mark.parametrize('request_text', [
    '请实际执行一次分子动力学。授权向 compute 分区的节点提交。然后分析温度漂移。',
    '请实际运行 GCMC，再分析误差。请说明能否判断平衡。',
    '帮我实际计算这批材料的孔径，然后分析结果。',
    '请帮我实际模拟甲烷吸附，然后输出结果。',
    '请实际提交这次计算并分析结果。',
])
def test_direct_actual_mandate_is_supported(request_text):
    assert explicitly_authorizes_execution(request_text)
    assert GoalContract.from_user_message(request_text).execution_authorized


@pytest.mark.parametrize('request_text', [
    '请实际执行这项计算然后分析吗？',
    '请实际执行了什么？然后分析。',
    '请实际执行这项计算然后分析，等我确认后再提交。',
    '请实际执行这项计算然后分析。先确认再启动。',
    '请实际执行这项计算然后分析。暂不提交。',
    '请实际执行这项计算然后分析。不要提交作业。',
    '请实际执行这项计算然后分析。只给方案。',
    '如果空闲，请实际执行计算然后分析。',
    '请实际执行计算然后分析，如果资源够。',
    '能否请实际执行计算然后分析？',
    '能不能帮我实际计算然后分析？',
    '还未授权。请实际执行计算然后分析。',
    '我没有让你帮我实际执行计算然后分析。',
    '请解释“请实际执行计算然后分析”的含义。',
    '示例。请实际执行计算然后分析。',
    '用户说请实际执行计算然后分析。',
    '请实际执行计算然后分析。Please wait for approval.',
    '只读检查。请实际执行计算然后分析。',
    '请实际执行。然后分析。',
    '请实际执行前让我确认。然后计算分析。',
    '请实际执行之前问我，然后计算分析。',
    '请实际执行以下计算然后分析，但先问我。',
    '请实际执行前的检查，然后只分析。',
    '如果我同意。请实际执行模拟然后分析。',
    '请实际计算要多少费用，然后做分析。',
    '请实际执行模拟然后分析。先给我看计划。',
    '请实际执行模拟然后分析。等我授权。',
    '请实际执行这段计算后分析。先征求用户意见。',
    '请实际执行过哪些模拟然后分析。',
    '请实际执行这段模拟然后分析。请先获取我的批准。',
])
def test_no_new_authority_from_non_commands(request_text):
    assert not explicitly_authorizes_execution(request_text)
    assert not GoalContract.from_user_message(request_text).execution_authorized


@pytest.mark.parametrize("text", [
    "哪些数据能用？请实际用 Python 计算，交付选择性分析结果。",
    "请实际使用Python3复算，再分析重算误差。",
    "请帮我实际通过 R语言 计算，然后分析。",
])
def test_mediated_calculation(text):
    assert explicitly_authorizes_execution(text)
    assert GoalContract.from_user_message(text).execution_authorized


@pytest.mark.parametrize("text", [
    "请实际用 Python 计算前让我确认方案，然后分析。",
    "请实际用 Python 计算的脚本怎么写？然后分析。",
    "如果有数据，请实际使用 Python 计算，然后分析。",
    "请实际用 Python 计算，先给计划。然后分析。",
    "说明“请实际用 Python 计算，然后分析”的意思。",
])
def test_mediated_calculation_still_requires_user(text):
    assert not explicitly_authorizes_execution(text)
    assert not GoalContract.from_user_message(text).execution_authorized
