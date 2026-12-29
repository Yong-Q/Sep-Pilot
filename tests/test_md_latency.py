from agents.md_latency import record, slow_nodes
from agents.node_inventory import profiled_resources


def test_repeat_review_does_not_invent_a_second_slow_job(tmp_path):
    place = dict(reported_node='a', job_id='1')
    for _ in range(2):
        record(tmp_path, place, {'interface': 430}, now=0)
    assert not slow_nodes(tmp_path, now=5)
    record(tmp_path, dict(place, job_id='2'), {'interface': 440}, now=10)
    assert slow_nodes(tmp_path, now=11) == ['a']
    assert not slow_nodes(tmp_path / 'other', now=11)
    assert not slow_nodes(tmp_path, now=1801)
    record(tmp_path, dict(place, job_id='3'), {'interface': 2}, now=20)
    assert not slow_nodes(tmp_path, now=21)


def test_only_md_ties_are_affected_and_pins_survive():
    snapshot = dict(verified=True, slow_md_interfaces=['a'], policy=dict(excluded_nodes=[],
        allowed_states=['idle']), nodes={n:dict(name=n, partitions=['compute'], states=['idle'],
        cpus=dict(total=32, idle=8), memory=dict(verified=True, available_for_scheduling_mib=16384))
        for n in 'ab'})

    def choose(tool='run_md_optimize', **kwargs):
        return profiled_resources(snapshot, tool, cpus=2, memory_mb=4096, **kwargs)['nodelist']

    assert choose() == 'b'
    assert choose('run_pore_analysis') == 'a'
    assert choose(nodelist='a') == choose(preferred_nodelist='a') == 'a'
    snapshot['policy']['preferred_nodes'] = ['a']
    assert choose() == 'a'
    snapshot['policy']['excluded_nodes'] = ['b']
    assert choose() == 'a'
