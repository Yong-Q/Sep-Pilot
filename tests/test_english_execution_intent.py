"""Explicit user execution and the boundary between requests and examples."""
import pytest

from agents.goal_contract import GoalContract, explicitly_authorizes_execution


def test_native_pore_question_is_a_single_authorized_request():
    q = ('Which MOF has the larger pore limiting diameter and by how much? '
         'Use Zeo++ on /work/gcmc_agent/reports/a.cif and /work/gcmc_agent/reports/b.cif. '
         'Give me both diameters in angstroms. Run the calculations now and reply in chat.')
    goal = GoalContract.from_user_message(q)
    assert goal.execution_authorized and not goal.requires_plan_approval
    assert explicitly_authorizes_execution(q) and goal.original_goal == q
    assert not goal.method


@pytest.mark.parametrize('path', [
    '/work/gcmc_agent/reports/a.cif', './pipeline/GCMC/reports/a.cif',
    '../reports/cdft/screen.cif', 'reports/gcmc_agent/test.cif',
    r'X:\gcmc_agent\reports\structure.cif', 'https://host/pipeline/gcmc/a.cif',
])
def test_locations_are_not_scientific_requests(path):
    text = f'Check pore diameters in {path}.'
    goal = GoalContract.from_user_message(text)
    assert not goal.requires_plan_approval and not goal.method
    prior = GoalContract.from_user_message('Hello')
    prior.apply_user_message(text)
    assert not prior.requires_plan_approval and not prior.method
    assert not explicitly_authorizes_execution(text)


@pytest.mark.parametrize('command', [
    'Please run both simulations now and summarize the results.',
    'Run the calculations now and reply in chat.',
    'Submit these jobs immediately!', 'Please execute the workflow now.',
    'Start now.', 'Immediately run the batch.', 'Perform the analysis now.',
    'Run both jobs now. Do not ask me for confirmation.',
])
def test_direct_execution_keeps_the_graph_and_science_contract(command):
    base = 'Generate the input and report GCMC uptake of CH4 at 298 K.'
    goal = GoalContract.from_user_message(base)
    assert goal.requires_plan_approval and not goal.execution_authorized
    assert explicitly_authorizes_execution(command)
    assert goal.apply_user_message(command)
    assert goal.execution_authorized and goal.requires_plan_approval
    assert goal.method == 'GCMC' and goal.parameters['temperature_K'] == 298
    assert goal.approved_plan_version == 0 and not goal.approved_nodes
    assert not goal.guard_tool_call('run_cdft', {'action': 'pipeline'})[0]
    assert GoalContract.from_user_message(base + ' ' + command).execution_authorized


@pytest.mark.parametrize('text', [
    'Can you run the calculations now?', 'Would you please execute now?',
    'Run now?', 'The documentation says “run the calculations now”.',
    "Translate 'Run the jobs now'.", 'Example: "run the calculations now".',
    'Explain the phrase run the calculations now.',
    'If approved, run the calculations now.', 'If approved,\nrun the calculations now.',
    'Run the jobs now if authorized.', 'Start now only after I confirm.',
    'Wait for confirmation. Run the simulation now.',
    'Run now; ask me first.', 'Run now, provided the budget allows it.',
    'Never run the job now.', "Don't submit any jobs. Execute now.",
    'Generate inputs without executing. Run now.',
    'Read-only. Run the jobs now.', 'Dry run only. Start now.',
    'Do not run this now.', 'Do not run the calculations now.',
])
def test_noncommands_and_holds_do_not_authorize_submission(text):
    assert not explicitly_authorizes_execution(text)
    assert not GoalContract.from_user_message(text).execution_authorized
    goal = GoalContract.from_user_message('Generate a GCMC report.')
    goal.apply_user_message(text)
    assert not goal.execution_authorized


@pytest.mark.parametrize('text', [
    'Use the file /project/approved/structure.cif', 'Explain what approved means.',
    'If approved, proceed.', 'The plan is not approved.', 'Should I approve?',
    'The example says “go ahead”.',
])
def test_followup_does_not_promote_mentioned_approval(text):
    goal = GoalContract.from_user_message('Generate and analyze the GCMC calculations.')
    goal.apply_user_message(text)
    assert not goal.execution_authorized


@pytest.mark.parametrize('text', ['Approved.', 'Go ahead!', 'I approve the plan.', 'Approve the proposed complete plan.'])
def test_intentional_followup_approval_still_works(text):
    goal = GoalContract.from_user_message('Generate and analyze the GCMC calculations.')
    goal.apply_user_message(text)
    assert goal.execution_authorized and goal.approved_plan_version == 0


@pytest.mark.parametrize('text', [
    'Use GCMC/MD.', 'Use GCMC/MD/TST.', 'Run GCMC/MD with separate inputs.',
])
def test_path_filter_keeps_scientific_method_lists(text):
    assert GoalContract.from_user_message(text).method == 'GCMC'
