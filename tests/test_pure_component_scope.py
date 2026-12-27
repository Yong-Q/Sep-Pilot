import pytest
from agents.goal_contract import GoalContract, is_readonly_request, prohibits_submission

@pytest.mark.parametrize('text', [
    'Calculate pure-component uptake of CO2 and N2. Do not simulate a mixture.',
    'Please run single-component isotherms for H2 and CH4, never run mixture simulations.',
    "Don't run a gas mixture. Compute pure gas adsorption for CO2 and N2.",
    '请分别计算单组分 CO2 和 N2 吸附，不要模拟混合气体。',
    '计算纯气体的吸附量，不要计算混合物。',
])
def test_disjoint_exclusion_keeps_plan_but_does_not_add_authority(text):
    goal = GoalContract.from_user_message(text)
    assert goal.execution_mode == 'workflow'
    assert goal.requires_plan_approval and not goal.execution_authorized
    assert goal.parameters['pure_components_only']
    assert not goal.guard_tool_call('run_gcmc_isotherm', {'gas':'CO2'})[0]

@pytest.mark.parametrize('text', [
    'Do not simulate a mixture.',
    'Do not simulate a mixture. Compute the mixture uptake.',
    'Do not calculate pure-component uptake. Do not simulate a mixture.',
    'Explain how to calculate pure-component uptake. Do not simulate a mixture.',
    'Calculate pure-component adsorption. Do not run any simulations.',
    'Calculate single-component adsorption. Do not run a mixture. Never submit jobs.',
    'Only inspect logs. Calculate pure-component uptake. Do not simulate a mixture.',
    'Calculate pure gas uptake. Do not simulate a mixture or any pure gas.',
    '请计算纯组分吸附，不要模拟混合气，不要提交作业。',
    '只读检查单组分吸附，不要模拟混合气。',
    '不要计算混合气体。',
])
def test_global_stop_remains_authoritative(text):
    assert is_readonly_request(text) and prohibits_submission(text)
    assert not GoalContract.from_user_message(text).execution_authorized

def test_typed_science_scope_survives_checkpoint_and_approval():
    goal = GoalContract.from_user_message('Calculate pure-component uptake of N2 and CO2. Do not simulate a mixture.')
    goal.propose_plan()
    goal.approve_pending_plan()
    goal = GoalContract.from_dict(goal.to_dict())
    for gas in ['CO2','N2']:
        assert goal.guard_tool_call('run_gcmc_isotherm', {'gas':gas})[0]
    assert goal.guard_tool_call('run_gcmc_batch', {'gases':['CO2','N2']})[0]
    for gas in ['N2+CO2','N2/CO2','binary mixture','CO2,N2','CH4']:
        assert not goal.guard_tool_call('run_gcmc_isotherm', {'gas':gas})[0]
    assert not goal.guard_tool_call('submit_job',{'command':'simulate'})[0]
    assert not goal.guard_tool_call('run_gcmc_batch', {'gases':['N2 + CO2']})[0]

def test_correction_cannot_silently_reuse_prior_authority():
    g = GoalContract.from_user_message('直接执行 GCMC。')
    assert g.execution_authorized
    assert g.apply_user_message('分别计算纯气体 CH4 和 CO2，不要模拟混合气。')
    assert g.execution_mode == 'workflow' and not g.execution_authorized
    assert g.parameters['pure_components_only']


@pytest.mark.parametrize('message,budget', [
    ('Run GCMC with 1,000 production cycles per gas. Do not simulate a mixture.', 1000),
    ('GCMC at 0.2 bar. Use 700 cycles. Do not change the force field.', 700),
    ('Perform GCMC with 200 equilibration cycles and 900 production cycles.', 900),
    ('GCMC with 800 production cycles and 200 equilibration cycles.', 800),
    ('GCMC with 200 equilibration cycles.', None),
    ('GCMC at 1.2 bar. Do not use 500 production cycles.', None),
])
def test_production_budget_not_erased_by_unrelated_restrictions(message, budget):
    assert GoalContract.from_user_message(message).parameters.get('cycles') == budget


def test_previous_read_only_can_receive_a_plan_without_permission_to_launch():
    g = GoalContract.from_user_message('Only inspect the input files.')
    g.apply_user_message('Compute pure-component uptake for CH4 and CO2. Do not run a mixture simulation.')
    assert g.execution_mode == 'workflow' and not g.execution_authorized
    assert g.requires_plan_approval


@pytest.mark.parametrize('text', [
    'For A and B run separate pure-component isotherms. Do not simulate a mixture.',
    'For MOF-5 please calculate single-component uptake. Do not run a mixture.',
    '对材料A分别计算单组分吸附量。不要模拟混合气。',
])
def test_subject_before_action_can_scope_a_plan(text):
    g = GoalContract.from_user_message(text)
    assert g.execution_mode == 'workflow'
    assert g.parameters['pure_components_only'] and not g.execution_authorized


@pytest.mark.parametrize('text', [
    'If authorized, run single-component adsorption. Do not simulate a mixture.',
    'Read this example: "Calculate pure-component adsorption." Do not simulate a mixture.',
    'For A run pure-component uptake. Do not simulate a mixture. Do not execute any jobs.',
])
def test_exclusions_do_not_override_conditional_or_quoted_context(text):
    assert GoalContract.from_user_message(text).execution_mode == 'read_only'


@pytest.mark.parametrize('text', [
    '对材料甲和材料乙均计算 CH4、N2 的单组分吸附量。禁止模拟混合气。',
    '请针对 A 与 B 分别模拟纯气体吸附，不要计算混合物。',
])
def test_multiple_materials_do_not_invalidate_pure_component_scope(text):
    g = GoalContract.from_user_message(text)
    assert g.execution_mode == 'workflow' and g.parameters['pure_components_only']
    assert not g.execution_authorized


@pytest.mark.parametrize('text', [
    '对材料甲不要计算纯组分，也不要模拟混合气。',
    '如果批准，对 A 和 B 计算纯组分吸附。禁止模拟混合气。',
    '对样品是否需要计算单组分吸附？禁止模拟混合气。',
])
def test_multi_subject_negations_do_not_implicitly_lift_holds(text):
    assert not GoalContract.from_user_message(text).execution_authorized


@pytest.mark.parametrize('text,method', [
    ('Plan the outstanding targets.', ''), ('Check the outputstream.', ''),
    ('Use string-TST for diffusion.', 'TST'), ('请用TST计算扩散', 'TST'),
])
def test_transition_state_theory_is_a_token(text,method):
    from agents.goal_contract import extract_method
    assert extract_method(text) == method
