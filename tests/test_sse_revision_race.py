"""A state change during an asynchronous read must still reach the browser."""
import asyncio
import json
from types import SimpleNamespace

import api


def test_each_subscriber_receives_change_that_arrived_during_initial_read(monkeypatch):
    async def scenario():
        count = 5
        start = asyncio.Event()
        release = asyncio.Event()
        revisions = {str(n): 0 for n in range(count)}
        seen = []
        conversations = {key: SimpleNamespace(session=None, is_processing=True,
            current_agent="analyst", current_status="running", current_uid=key,
            interrupt_requested=False, conv_id=key) for key in revisions}
        monkeypatch.setattr(api.session_manager, "get_user", lambda user:
                            SimpleNamespace(get_conversation=conversations.get))
        async def wait(*args):
            raise AssertionError("missed update: asked to wait instead of refreshing")
        monkeypatch.setattr(api, "_workflow_events", SimpleNamespace(
            revision=lambda user, cid: revisions[cid], wait=wait))
        async def project(conv):
            revision = revisions[conv.conv_id]
            if revision == 0:
                seen.append(conv.conv_id)
                if len(seen) == count:
                    start.set()
                await release.wait()
            return {"conv_id": conv.conv_id, "step": "done" if revision else "running"}
        monkeypatch.setattr(api, "_workflow_state_async", project)
        async def connected():
            return False
        async def receive(cid):
            response = await api.conversation_events(SimpleNamespace(is_disconnected=connected), cid, "user")
            stream = response.body_iterator
            try:
                for expected, step in enumerate(("running", "done")):
                    frame = json.loads((await stream.__anext__()).split("data: ", 1)[1])
                    assert frame["workflow"] == {"conv_id": cid, "step": step}
                    assert frame["revision"] == expected
            finally:
                await stream.aclose()
        subscribers = [asyncio.create_task(receive(cid)) for cid in revisions]
        await asyncio.wait_for(start.wait(), 2)
        for cid in revisions:
            revisions[cid] += 1
        release.set()
        await asyncio.wait_for(asyncio.gather(*subscribers), 2)
    asyncio.run(scenario())


def test_idle_streams_leave_executor_available_and_wake_only_the_owner():
    from concurrent.futures import ThreadPoolExecutor
    async def scenario():
        broker = api._ScopedEventBroker()
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=2))
        # Twenty tabs belong to five tenants, all viewing an identically named conversation.
        waiters = [asyncio.create_task(broker.wait(str(i % 5), "common", 0))
                   for i in range(20)]
        await asyncio.sleep(0)
        try:
            await asyncio.wait_for(asyncio.to_thread(broker.publish, "1", "common"), 1)
            selected = waiters[1::5]
            assert await asyncio.wait_for(asyncio.gather(*selected), 1) == [1] * 4
            assert all(not w.done() for w in waiters if w not in selected)
        finally:
            for waiter in waiters:
                waiter.cancel()
            await asyncio.gather(*waiters, return_exceptions=True)
        assert not broker._waiters
        assert await broker.wait("1", "common", 0) == 1
        assert await broker.wait("other", "idle", 0, timeout=0.001) == 0
        assert not broker._waiters
    asyncio.run(scenario())
