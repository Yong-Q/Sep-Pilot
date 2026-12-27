"""Redirects must survive slow tools and restarts without crossing conversations."""
import asyncio
import threading
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

import api
from auth import ConversationState, _conv_to_dict, _conv_from_dict


@pytest.fixture
def queue(monkeypatch):
    conv = ConversationState(username='u', conv_id='c', current_uid='active')
    saved = []
    calls = []
    tasks = []
    user = SimpleNamespace(get_conversation=lambda cid: conv if cid == 'c' else None)
    manager = SimpleNamespace(get_user=lambda _: user,
        persist_conversations=lambda *a, **kw: saved.append(_conv_to_dict(conv)))
    monkeypatch.setattr(api, 'session_manager', manager)
    monkeypatch.setattr(api, '_schedule_lifecycle', tasks.append)
    monkeypatch.setattr(api, '_get_conv_lock', lambda *args: threading.Lock())
    async def run(*args, **kwargs):
        calls.append((args, kwargs))
    async def prepare(*args, **kwargs):
        return None
    monkeypatch.setattr(api, '_ensure_api_session', prepare)
    monkeypatch.setattr(api, 'run_agent_background', run)
    return conv, user, saved, calls, tasks


@pytest.mark.parametrize('busy', (True, False))
def test_redirect_at_idle_dag_and_during_main_turn(queue, busy):
    conv, user, saved, calls, tasks = queue
    conv.is_processing = busy
    async def body():
        return {'message': 'change pressure to 2 bar'}
    async def run():
        await api.interrupt_conversation('c', SimpleNamespace(json=body), 'u')
        assert saved[-1]['queued_redirect'] == 'change pressure to 2 bar'
        assert saved[-1]['queued_redirect_uid'] != 'active'
        assert conv.is_processing
        await tasks.pop()
    asyncio.run(run())
    assert calls == [(('u', 'change pressure to 2 bar', 'c'), {})]
    assert not conv.queued_redirect


def test_restart_replays_only_unarchived_turn_in_original_scope(queue):
    conv, user, saved, calls, tasks = queue
    async def run():
        await api._reserve_redirect(conv, 'u', 'change cycles', 'uid2', 'client2')
        tasks.pop().close()
        current = _conv_from_dict(saved[-1])
        current.username = 'u'
        user.get_conversation = lambda _: current
        api._restore_redirect(current, 'other')
        assert not tasks
        api._restore_redirect(current, 'u')
        await tasks.pop()
        api._restore_redirect(current, 'u')
        assert not tasks
        assert calls == [(('u', 'change cycles', 'c'), {'client_turn_id': 'client2'})]
        for changes in (dict(interrupt_requested=True), dict(current_uid='newer'),
                        dict(messages_history=[dict(role='user', turn_uid='uid2')])):
            assert not _conv_from_dict(dict(saved[-1], **changes)).queued_redirect
    asyncio.run(run())


def test_persist_failure_keeps_execution_paused(queue, monkeypatch):
    conv, _, _, calls, tasks = queue
    def unavailable(*args, **kwargs):
        raise OSError('temporary failure')
    monkeypatch.setattr(api.session_manager, 'persist_conversations', unavailable)
    with pytest.raises(HTTPException) as error:
        asyncio.run(api._reserve_redirect(conv, 'u', 'change cycles', 'uid2'))
    assert error.value.status_code == 503
    assert conv.interrupt_requested and not conv.is_processing and not calls and not tasks


def test_late_interrupt_body_cannot_replace_newer_pause(queue):
    conv, _, _, calls, tasks = queue
    async def body():
        from agents.workflow_user_control import advance_user_control
        advance_user_control(conv)
        return {'message': 'stale'}
    with pytest.raises(HTTPException) as error:
        asyncio.run(api.interrupt_conversation('c', SimpleNamespace(json=body), 'u'))
    assert error.value.status_code == 409
    assert not conv.interrupt_message and not calls and not tasks
