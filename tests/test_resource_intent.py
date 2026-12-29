from types import SimpleNamespace

from agents.resource_intent import resource_intent


def intent(*messages):
    return resource_intent(SimpleNamespace(original_goal=messages[0], directives=list(messages)), [
        {'step_id':'cdft','tool':'run_cdft'}, {'step_id':'md','tool':'run_md_optimize'}])


def test_model_resource_arguments_never_establish_user_constraints():
    assert intent('计算CO2吸附，自动选择资源') == {'resource_constraints': [], 'resource_pins': {}}
    assert not intent('1核必须改，智能化调度')['resource_constraints']


def test_explicit_cpu_limit_is_scoped_to_named_tool_and_has_native_provenance():
    out = intent('MD只用4核，cDFT最多使用16核')
    assert {(c['step_id'],c['field'],c['kind'],c['value']) for c in out['resource_constraints']} == {
        ('md','cpus','exact',4),('cdft','cpus','max',16)}
    assert all(c['source']=='user' and c['basis'].startswith('authenticated_goal:') for c in out['resource_constraints'])


def test_memory_limit_and_node_selection_require_explicit_user_language():
    out = intent('cDFT最多使用32GB内存，限定节点node25或node26')
    assert out['resource_constraints'][0]['value']==32768
    assert out['resource_pins']['cdft']['nodelist']==['node25','node26']
    assert 'md' not in out['resource_pins']
    assert not intent('node25好像有空闲，为什么1核？')['resource_pins']


def test_user_can_release_old_exact_cpu_constraint_for_automatic_sizing():
    assert not intent('cDFT只用1核', 'cDFT核数改为自动调度')['resource_constraints']


def test_latest_explicit_cpu_change_overrides_previous_value_but_not_other_limits():
    out = intent('固定使用4核，内存最多8GiB', '核数改为8核')
    for step in ('cdft','md'):
        constraints=[c for c in out['resource_constraints'] if c['step_id']==step]
        assert {(c['field'],c['kind'],c['value']) for c in constraints} == {
            ('cpus','exact',8),('memory_mb','max',8192)}


def test_automated_messages_and_negated_requests_cannot_pin_allocation():
    out=intent('执行计算', '[系统]固定使用1核', '不要使用1核')
    assert not out['resource_constraints']


def test_negative_and_question_mentions_are_not_cpu_one_instructions():
    for message in ('不是让你用1核，应该自动调度','不需要固定用1核','为什么只用1核'):
        assert not intent(message)['resource_constraints']


def test_maximum_and_explicit_revision_are_honored():
    controls=intent('cDFT不超过4核')['resource_constraints']
    assert [(c['kind'],c['value']) for c in controls]==[('max',4)]
    controls=intent('cDFT最多使用4核','cDFT改为8核')['resource_constraints']
    assert [(c['kind'],c['value']) for c in controls]==[('exact',8)]


def test_single_tool_memory_clause_inherits_that_tool_scope():
    controls=intent('MD使用4核，内存16GB')['resource_constraints']
    assert {c['step_id'] for c in controls}=={'md'}


def test_explicit_mpi_processes_are_native_cpu_controls_for_md():
    controls=intent('做分子动力学，使用4个MPI进程')['resource_constraints']
    assert [(c['step_id'],c['field'],c['value']) for c in controls]==[('md','cpus',4)]
    controls=intent('cDFT使用8个CPU')['resource_constraints']
    assert [(c['step_id'],c['value']) for c in controls]==[('cdft',8)]


def test_authorized_partition_node_pair_survives_queue_fallback():
    for prefix in ['批准在', '授权在', '限 ']:
        pins=intent(prefix+' compute 分区 node25 提交作业')['resource_pins']
        assert pins['cdft']==dict(partition=['compute'],nodelist=['node25'])
    assert intent('批准在 debug 分区 node04 或 node05 提交作业')['resource_pins']['md']['nodelist']==['node04','node05']
    assert not intent('是否批准在 compute 分区 node25 提交？')['resource_pins']
    assert not intent('建议在 compute 分区 node25 提交')['resource_pins']


def test_authorized_node_and_explicit_slurm_cpu_ram_tuple():
    goal = '授权在 gpu 分区的 gpu2 节点提交一个纯 CPU 批作业，固定 2 核、4096 MiB、30 分钟，不申请 GPU。'
    assert intent(goal)['resource_pins']['cdft'] == {'partition': ['gpu'], 'nodelist': ['gpu2']}
    for text, cpus, mem in [(goal, 2, 4096), ('每个作业 1 核 2048 MiB', 1, 2048),
                            ('单作业 4 核 + 8GiB', 4, 8192)]:
        assert {(c['field'], c['kind'], c['value']) for c in intent(text)['resource_constraints']} == {
            ('cpus', 'exact', cpus), ('memory_mb', 'exact', mem)}


def test_resource_tuple_neither_guesses_nor_leaks_between_tools():
    for text in ['建议每个作业 1 核 2 GiB', '不要固定2核、4096MiB', '每个作业 1 核 2 GiB？']:
        assert not intent(text)['resource_constraints']
    for text in ['固定2核、4096MiB文件', '固定2核 4GiB/核', '使用 2GB 文件']:
        assert not any(c['field'] == 'memory_mb' for c in intent(text)['resource_constraints'])
    result = intent('cDFT固定 2 核、4 GiB，MD每个作业 3 核 6144 MiB')['resource_constraints']
    assert {(c['step_id'], c['value']) for c in result if c['field'] == 'memory_mb'} == {
        ('cdft', 4096), ('md', 6144)}
