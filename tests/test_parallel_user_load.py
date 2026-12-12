"""Five independent callers use the real dispatcher and lightweight local tools."""
import json
import statistics
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from tests.test_parallel_workflow import factory, node


def test_concurrent_dispatch_pause_edit_and_resume(factory, tmp_path):
    users = 5
    calls = Counter()
    lock = threading.Lock()
    entered = threading.Event()
    release = threading.Event()
    durations = []
    runtimes = []
    for user in range(users):
        path = tmp_path / f'input-{user}.txt'
        path.write_text(f'scientific input {user}')
        rt = factory([node('read', str(path)), node('analyze', str(path), deps=['read'])],
                     username=f'user{user}', cid=f'case{user}')
        runtime_tool = rt.main.registry.get('read_file')
        native_read = runtime_tool.execute

        def read(args, *, user=user, native_read=native_read, path=path):
            assert args['path'] == str(path)
            with lock:
                calls[user] += 1
            if user == 0:
                entered.set()
                assert release.wait(15)
            return native_read(args)

        runtime_tool.execute = read
        rt.start(1)
        runtimes.append(rt)

    def tick(rt):
        begin = time.monotonic()
        rt.tick()
        with lock:
            durations.append(time.monotonic() - begin)

    def round_(pool, active):
        # Two independent pollers each see these conversations.
        futures = [pool.submit(tick, rt) for rt in active for _ in range(2)]
        for future in futures:
            future.result(timeout=20)

    # Pause one caller, edit the pending node's contract, and leave another
    # caller's tool in flight. The remaining three must complete before release.
    last = runtimes[-1]
    last.store.user_pause(last.workflow_id, True)
    plan = last.main.goal_contract.approved_nodes
    plan[1]['arguments']['limit'] = 1
    last.main.goal_contract.approved_plan_version = 2
    line = last._line()
    last.task_lines.apply_workflow_patch(line['line_id'], [
        {'operation':'upsert','step_id':'analyze','node':plan[1]}], 1, 2, 'test read limit')
    last.start(2, preserve_user_pause=True)

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=10) as pool:
        try:
            round_(pool, runtimes)
            assert entered.wait(10)
            deadline = t0 + 15
            while not all(rt.snapshot()['status'] == 'completed' for rt in runtimes[1:-1]):
                assert time.monotonic() < deadline
                round_(pool, runtimes[1:-1])
            independent_seconds = time.monotonic() - t0
            assert calls[4] == 0 and last.snapshot()['user_paused']
        finally:
            release.set()
        last.store.user_pause(last.workflow_id, False)
        deadline = time.monotonic() + 15
        while any(rt.snapshot()['status'] != 'completed' for rt in runtimes):
            assert time.monotonic() < deadline
            round_(pool, runtimes)
    elapsed = time.monotonic() - t0
    assert calls == Counter({i: 2 for i in range(users)})
    assert last.snapshot()['nodes']['analyze']['contract']['arguments']['limit'] == 1
    assert not last.store.snapshot()['leases']
    tokens = [n['token'] for rt in runtimes for n in rt.snapshot()['nodes'].values()]
    assert len(set(tokens)) == 2*users
    receipt = {'workflows': users, 'nodes_completed': len(tokens), 'worker_tool_calls': sum(calls.values()),
               'elapsed_seconds': elapsed, 'independent_sessions_completed_seconds': independent_seconds,
               'tick_samples': len(durations), 'tick_median_seconds': statistics.median(durations),
               'tick_max_seconds': max(durations), 'paused_workflow_plan_version': last.snapshot()['plan_version']}
    print('CONCURRENT_WORKFLOW_SAMPLE', json.dumps(receipt))
