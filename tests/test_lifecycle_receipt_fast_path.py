"""Stable pending receipts avoid parsing large mailboxes. Writes remain transactional."""
from contextlib import contextmanager
import json
import os

import pytest

from agents import lifecycle
from agents.state_io import json_transaction


DETAILS = {"negotiation_owner": "lead-orchestrator"}


def _waiting(tmp_path):
    store = lifecycle.LifecycleStore(tmp_path / "lifecycle.json")
    event = store.emit("plan_patch_proposed", {})
    store.receipt(event, "main_chat", "waiting_user", DETAILS)
    store.pending()
    return store, event


def test_idle_waiting_user_does_not_reopen_mailbox_per_receipt(tmp_path, monkeypatch):
    store, event = _waiting(tmp_path)
    with json_transaction(store.path) as data:
        data["events"]["history"] = dict(event_id="history", main_chat="delivered",
                                         supervisor="delivered", payload={"history": "x" * 2_000_000})
    pending, = store.pending()
    pending["main_chat_receipt"]["negotiation_owner"] = "detached"
    before = store.path.stat()
    monkeypatch.setattr(lifecycle, "json_transaction", lambda *_: pytest.fail("reread historical events"))
    monkeypatch.setattr(lifecycle._event_wakeup, "set", lambda: pytest.fail("unnecessary replay"))
    for _ in range(10):
        store.receipt(event, "main_chat", "waiting_user", DETAILS)
    assert store.path.stat() == before
    assert store.pending()[0]["main_chat_receipt"] == DETAILS


@pytest.mark.parametrize("change", ["agent", "details", "status", "stamp"])
def test_changed_file_invalidates_negative_hint_even_during_lock_acquisition(tmp_path, monkeypatch, change):
    store, event = _waiting(tmp_path)
    guard = lifecycle._transaction_guard

    @contextmanager
    def raced(path):
        with json_transaction(path) as data:
            row = data["events"][event]
            if change == "agent":
                data["agents"]["main_chat"]["busy_event_id"] = event
            elif change == "details":
                row["main_chat_receipt"] = {"other": 3}
            elif change == "status":
                row["main_chat"] = "pending"
            else:
                row.pop("main_chat_updated_at")
        with guard(path):
            yield

    monkeypatch.setattr(lifecycle, "_transaction_guard", raced)
    store.receipt(event, "main_chat", "waiting_user", DETAILS)
    state = store.snapshot()
    row = state["events"][event]
    assert row["main_chat"] == "waiting_user" and row["main_chat_receipt"] == DETAILS
    assert row["main_chat_updated_at"]
    assert "busy_event_id" not in state["agents"]["main_chat"]


def test_same_size_same_mtime_replacement_is_still_fresh(tmp_path):
    store, event = _waiting(tmp_path)
    stamp = store.path.stat()
    replacement = tmp_path / "replacement"
    replacement.write_bytes(store.path.read_bytes().replace(b"lead-orchestrator", b"fake-orchestrator"))
    os.utime(replacement, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    os.replace(replacement, store.path)
    store.receipt(event, "main_chat", "waiting_user", DETAILS)
    assert store.snapshot()["events"][event]["main_chat_receipt"] == DETAILS


def test_changed_receipt_and_owned_claim_always_commit(tmp_path):
    store, event = _waiting(tmp_path)
    store.receipt(event, "main_chat", "waiting_user", {"new": True})
    assert store.snapshot()["events"][event]["main_chat_receipt"] == {"new": True}
    store.pending()
    store.receipt(event, "main_chat", "retry")
    assert store.claim(event, "main_chat")
    store.pending()
    store.receipt(event, "main_chat", "retry")
    assert store.snapshot()["events"][event]["main_chat"] == "retry"
    assert not store.snapshot()["agents"]["main_chat"].get("busy_event_id")


def test_untrusted_event_id_cannot_mask_another_receipt(tmp_path):
    store, event = _waiting(tmp_path)
    data = json.loads(store.path.read_text())
    data["events"]["other"] = data["events"].pop(event)
    data["events"][event] = dict(event_id=event, main_chat="pending", supervisor="pending")
    store.path.write_text(json.dumps(data))
    store.pending()
    store.receipt(event, "main_chat", "waiting_user", DETAILS)
    assert store.snapshot()["events"][event]["main_chat"] == "waiting_user"
