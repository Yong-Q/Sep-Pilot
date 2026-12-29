from copy import deepcopy
from agents.workflow_proposals import approval_summary


def test_sandbox_confirmation_is_concise_and_does_not_mutate_the_plan():
    node = dict(tool='run_analysis_sandbox', description='低于检出限的结果只报告边界',
                arguments=dict(input_files=[dict(path='/private/u/raw.csv')],
                               declared_outputs=[dict(name='bounds.csv')],
                               script='import csv\n' * 2000, timeout_seconds=90,
                               network_access=False))
    original = deepcopy(node)
    text = approval_summary(node)
    assert len(text) < 180 and 'import' not in text and '/private' not in text
    assert all(part in text for part in ('边界', 'raw.csv', 'bounds.csv', '90', '离线'))
    assert node == original
    node['arguments']['script'] += 'print(1)'
    assert approval_summary(node) != text
    node['arguments']['network_access'] = True
    assert '请求联网' in approval_summary(node)


def test_simulation_parameters_are_still_visible():
    assert approval_summary(dict(tool='run_gcmc', arguments=dict(
        temperature=294, resource_review_id='internal'))) == 'temperature=294'
