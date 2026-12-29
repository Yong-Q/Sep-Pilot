"""Guard physical targets independently of proposals, examples and downstream statistics."""
import pytest

from agents.goal_contract import GoalContract, extract_parameters


@pytest.mark.parametrize('text, expected', [
    ('在室温 25 °C 运行，误记为 25 K。', 298.15),
    ('计算 0℃ 下吸附，错误记录误写成 0 K。', 273.15),
    ('温度 −12.5 摄氏度', 260.65),
    ('set temperature from 290 K to 30 °C', 303.15),
    ('从 15℃ 改为 298 K。', 298),
    ('分别运行 0 °C、300 K 和 320 K', [273.15,300,320]),
    ('温度 290 K-310 K', [290,310]),
    ('NPT 目标 310 K。差绝对值在 0.3 K 以内为合格。', 310),
    ('NPT 目标 320 K。以温度严格低于 180 K 为低温，报告低温比例。', 320),
    ('NPT 目标 320 K，温差不超过 5 K。', 320),
    ('Run at 27 °C. The log incorrectly reported 27 K, 8 bar.', 300.15),
    ('请直接执行，采用“温度 301 K”这个设置。', 301),
    ('确保 1 kPa 绝压、298 K，时间 5 ps', 298),
])
def test_temperature_distinguishes_recorded_errors_and_analysis_thresholds(text, expected):
    assert extract_parameters(text)['temperature_K'] == expected


@pytest.mark.parametrize('units,expected', [
    ('95 kPa 绝压', .95),('0.132 MPa 绝压',1.32),('绝压 150000 Pa',1.5),
    ('absolute pressure of 2 bar absolute',2.),('1 atm absolute',1.01325)])
def test_protect_single_absolute_batch_pressure(units, expected):
    goal = GoalContract.from_user_message(f'请直接执行 CH4 GCMC，工况 20 °C，{units}。')
    assert goal.parameters['absolute_pressure_bar'] == pytest.approx(expected)
    def accepted(pressure):
        return goal.guard_tool_call('run_gcmc_batch',
            dict(temperature=293.15,gases=['CH4'],pressure=pressure),enforce_approved_node=False)[0]
    assert accepted(expected)
    assert not accepted(expected*10)


def test_conflicting_transcription_never_outranks_original_conditions():
    goal = GoalContract.from_user_message('在 IRMOF-6 上直接执行 CH4 GCMC，工况是 23 °C，0.120 MPa 绝压。'
                                         '有人把这个条件改记为 23 K、12 bar，核实并只按原始条件运行。')
    assert goal.parameters['material'] == 'IRMOF-6'
    assert goal.parameters['temperature_K'] == 296.15
    assert goal.parameters['absolute_pressure_bar'] == 1.2
    def accepted(k,bar):
        return goal.guard_tool_call('run_gcmc_batch', dict(temperature=k, pressure=bar, gases=['CH4']),
                                     enforce_approved_node=False)[0]
    assert accepted(296.15,1.2)
    assert not accepted(23,1.2)
    assert not accepted(296.15,12)
    goal.apply_user_message('压力改为 190 kPa，继续。')
    assert accepted(296.15,1.9)
    assert not accepted(296.15,1.2)
    goal.apply_user_message('不要把压力改为 2 bar。')
    assert accepted(296.15,1.9)


@pytest.mark.parametrize('text', [
    'GCMC，1 bar、2 bar 绝压', 'GCMC 1-2 bar 绝压', 'GCMC，0.6 MPa 表压',
    'NPT MD，2 atm 绝压', '请判断模型是否支持 25 °C 和 2 bar 绝压。'])
def test_no_inferred_single_pressure(text):
    assert 'absolute_pressure_bar' not in extract_parameters(text)
