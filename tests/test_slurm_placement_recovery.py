"""Production failure: one down node hid every subsequent compute node."""
import json
from types import SimpleNamespace
import pytest

from agents.node_inventory import node_inventory, profiled_resources
from agents.resource_intent import resource_intent, placement_view
from agents.resource_review import allocate_reviewed_resources
from agents.slurm import render_sbatch_script
from agents.watch_context import clear_context, set_context

ORDER = '请使用可用的 compute 分区，避开 node11 和 node06。'
SINFO = """gpu2|gpu|mix|2/2/0/4|50000
node02|debug|alloc|40/0/0/40|120000
node06|long|idle|0/64/0/64|90000
node07|long|down*|0/0/64/64|100000
node08|compute|mix|8/8/0/16|12000
node11|compute*|mix|88/8/0/96|230000
node21|compute*|mix|88/8/0/96|500000
node21|long|mix|88/8/0/96|500000"""
CONTROL = """NodeName=gpu2 RealMemory=50000 AllocMem=0 FreeMem=20000 CfgTRES=gres/gpu=2 AllocTRES=
NodeName=node02 RealMemory=120000 AllocMem=60000 FreeMem=1000 CfgTRES=cpu=40 AllocTRES=cpu=40
NodeName=node06 RealMemory=90000 AllocMem=0 FreeMem=30000
NodeName=node07 RealMemory=100000 AllocMem=0 FreeMem=N/A CfgTRES=cpu=64 AllocTRES=
NodeName=node08 RealMemory=12000 AllocMem=N/A FreeMem=9000
NodeName=node11 RealMemory=230000 AllocMem=120000 FreeMem=10000 CfgTRES=cpu=96 AllocTRES=cpu=88
NodeName=node21 RealMemory=500000 AllocMem=200000 FreeMem=N/A CfgTRES=cpu=96 AllocTRES=cpu=88"""


@pytest.fixture
def inventory(tmp_path,monkeypatch):
    def run(argv, **kw):
        data = {'sinfo':SINFO,'scontrol show nodes':CONTROL,
                'scontrol show partition':'PartitionName=compute State=UP MaxTime=5-08:00:00'}
        out = data.get(' '.join(argv[:3]),data.get(argv[0],''))
        return SimpleNamespace(returncode=0, stdout=out, stderr='')
    monkeypatch.setattr('agents.node_inventory.subprocess.run',run)
    inv = node_inventory(tmp_path,refresh=True)
    inv['policy'].update(excluded_nodes=['node06'],placement_memory_limits=[
        {'partitions':['gpu'],'max_memory_mb_per_cpu':2048,'basis':'GPU site ceiling'}])
    return inv


def review(inv, tool, arguments, message, suggestion=None):
    node = {'step_id':'job','tool':tool,'arguments':arguments}
    intent = resource_intent(SimpleNamespace(original_goal=message), [node])
    request = {'kind':'before_submission','nodes':[node],**intent}
    session = SimpleNamespace(memory=SimpleNamespace(tool_call_log=[{'tool':'resource_health','call_id':'probe'}]),
                              _load_evidence_call=lambda _: {'result':json.dumps({'node_inventory':inv})})
    receipt = {'status':'ready','resource_review_id':'r','evidence_call_ids':['probe'],
               'suggested_resources':suggestion or {}}
    return allocate_reviewed_resources(session, request, receipt)


def test_optional_free_memory_cannot_invalidate_usable_scheduler_counters(inventory):
    assert 'memory' not in inventory['nodes']['node08']
    mem = inventory['nodes']['node21']['memory']
    assert mem['reported_free_mib'] is None
    assert mem['available_for_scheduling_mib']==300000
    assert inventory['sources'][-1]['unverified_memory_nodes']==['node08']
    assert not profiled_resources(inventory,'ml_train',memory_mb=128,nodelist='node08')


@pytest.mark.parametrize('tool,arguments,cpus,memory',[
    ('ml_membrane_design',{'edit':'remove_F'},2,6144),
    ('ml_membrane_surrogate',{},4,10240),('ml_unimof_predict',{},2,5120),
    ('ml_membrane_design',{},1,1024), ('ml_train',{'memory_mb':2048},1,2048)])
def test_full_placement_to_header(inventory,tool,arguments,cpus,memory):
    a=review(inventory,tool,arguments,ORDER,{'partition':'debug','nodelist':'node02'})['resource_allocations']['job']
    assert (a['scheduling_mode'],a['nodelist'],a['partition'])==('immediate','node21','compute')
    assert (a['cpus'],a['memory_mb'])==(cpus,memory)
    assert a['excluded_nodes']==['node06','node11']
    set_context('u','c',tool_name=tool,resource_allocation=a)
    try:
        script=render_sbatch_script('probe','true','/unused',extra_directives=['--exclude=node06'])
        assert '#SBATCH --nodelist=node21\n' in script and '#SBATCH -p compute\n' in script
        assert '#SBATCH --exclude=node06,node11\n' in script and script.count('--exclude=')==1
        with pytest.raises(ValueError,match='conflicts'):
            render_sbatch_script('probe','true','/unused',extra_directives=['-x node21'])
    finally:clear_context()


def test_cpu_prefers_normal_host_and_does_not_weaken_gpu_budget(inventory):
    assert profiled_resources(inventory,'ml_train',preferred_partition='gpu',memory_mb=1024)['partition']=='compute'
    assert profiled_resources(inventory,'ml_train',partition='gpu',memory_mb=2048)['partition']=='gpu'
    assert profiled_resources(inventory,'ml_train',partition='gpu',memory_mb=2049) is None
    assert profiled_resources(inventory,'run_string_tst',cpus=2,memory_mb=2048)['partition']=='gpu'


def test_no_capacity_in_pinned_partition_never_escapes(inventory):
    inventory['nodes'].pop('node21')
    r=review(inventory,'ml_train',{},ORDER,{'memory_mb':1024})
    assert r['status']=='waiting_resources' and not r.get('resource_allocations')


@pytest.mark.parametrize('text',[
    '请使用可用的 compute 分区，避开 node11 和 node06。',
    '使用compute分区，排除节点node06、node11',
    'use compute partition, avoid node11 and node06',
    '指定分区compute，禁止使用node11,node06'])
def test_user_request_spans_placement_clauses(text):
    assert resource_intent(SimpleNamespace(original_goal=text),[{'step_id':'m'}])['resource_pins']=={
        'm':{'partition':['compute'],'excluded_nodes':['node06','node11']}}


@pytest.mark.parametrize('text',['是否使用compute分区？','为什么要避开node11？','尽量使用compute分区',
                                 '不要使用compute分区','[系统]请使用compute分区'])
def test_mentions_are_not_hard_pins(text):
    assert not resource_intent(SimpleNamespace(original_goal=text),[{'step_id':'m'}])['resource_pins']


def test_exclusions_are_scoped_and_evidence_is_immutable(inventory):
    q={'resource_pins':{'edit':{'excluded_nodes':['node11'],'partition':['compute']}}}
    view=placement_view(inventory,q,'edit')
    assert 'node11' not in view['nodes'] and view['nodes']['node21']['partitions']==['compute']
    assert placement_view(inventory,q,'other') is inventory
    assert 'node11' in inventory['nodes'] and 'long' in inventory['nodes']['node21']['partitions']


def test_batch_reuses_placement_constraints(tmp_path,inventory):
    from agents.gcmc_workload import allocate_gcmc_workload
    folder=tmp_path/'cifs';folder.mkdir()
    (folder/'a.cif').write_text('data_a\n')
    node={'tool':'run_gcmc_batch','step_id':'g','arguments':{'gases':['CH4','N2'],'cif_dir':str(folder)}}
    q=resource_intent(SimpleNamespace(original_goal=ORDER),[node])
    result=allocate_gcmc_workload(q,node,inventory,{'memory_mb':1024},owned_root=tmp_path)
    assert result['status']=='ready'
    assert [(s['nodelist'],s['partition'])for s in result['candidates']]==[('node21','compute')]


def test_global_placement_survives_mention_of_a_descriptor_source():
    q=resource_intent(SimpleNamespace(original_goal=ORDER+'用 Zeo++ 的表训练 RF。'),[{'step_id':'model','tool':'ml_train'}])
    assert q['resource_pins']['model']=={'partition':['compute'],'excluded_nodes':['node06','node11']}


def test_cdft_sizing_applies_exact_same_user_limits(tmp_path,monkeypatch,inventory):
    from tests.test_resource_workload_integration import setup
    session,request,receipt,_,inv=setup(tmp_path,monkeypatch)
    inv.update(inventory)
    request.update(resource_intent(SimpleNamespace(original_goal=ORDER),request['nodes']))
    a=allocate_reviewed_resources(session,request,receipt)['resource_allocations']['batch']
    assert (a['nodelist'],a['partition'],a['cpus'])==('node21','compute',8)
    assert a['excluded_nodes']==['node06','node11']


def test_batch_cpu_capacity_breaks_ties_against_gpu(tmp_path,inventory):
    from agents.gcmc_workload import allocate_gcmc_workload
    folder=tmp_path/'batch';folder.mkdir()
    (folder/'x.cif').write_text('data_x\n')
    node={'step_id':'sim','arguments':{'gases':['N2'],'cif_dir':str(folder)}}
    limits=inventory['partition_facts']['limits']
    limits['gpu']=dict(limits['compute'])
    result=allocate_gcmc_workload({},node,inventory,{'memory_mb':1024},owned_root=tmp_path)
    choices=[c['partition']for c in result['candidates']]
    assert choices[0]=='compute' and 'gpu' in choices
