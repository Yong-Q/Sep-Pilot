"""A retained failed attempt needs current delegation after another step changes."""
import copy
from concurrent.futures import ThreadPoolExecutor

import pytest

from agents.state_io import json_transaction
from tests.test_repair_event_isolation import setup


@pytest.mark.parametrize("change", ["plan", "goal", "both"])
def test_reapproval_refreshes_only_the_current_diagnostic_handoff(tmp_path, monkeypatch, change):
    machine, store, _, _ = setup(tmp_path)
    runtime = machine.runtime
    proof = {"call_id": "source", "call_sha256": "ab" * 32}
    monkeypatch.setattr(machine, "_source", lambda state, step: proof)
    with json_transaction(store.path) as data:
        workflow = data["workflows"]["workflow"]
        workflow["failure_recovery"]["incidents"].clear()
        workflow["outbox"].clear()
    first = machine.observe("one")
    before = runtime.snapshot()
    old_event = before["outbox"][first["event_id"]]
    assert machine.current_event(old_event)
    assert machine.observe("one") is None
    goal = runtime.main.goal_contract.to_dict()
    if change in ("goal", "both"):
        goal["version"] += 1
    if change in ("plan", "both"):
        goal["approved_plan_version"] += 1
        goal["approved_nodes"][1]["arguments"]["output_path"] = "changed.md"
    with json_transaction(store.path) as data:
        workflow = data["workflows"]["workflow"]
        workflow["goal_contract"] = copy.deepcopy(goal)
        workflow["plan_version"] = goal["approved_plan_version"]
        workflow["nodes"]["two"]["contract"] = copy.deepcopy(goal["approved_nodes"][1])
    assert machine.observe("one") is None  # Main session has yet to adopt this approval.
    runtime.main.goal_contract.to_dict = lambda: copy.deepcopy(goal)
    assert not machine.current_event(old_event)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(machine.observe, ["one", "one"]))
    renewed = [result for result in results if result]
    assert len(renewed) == 1
    assert renewed[0]["incident_id"] != first["incident_id"]
    current = runtime.snapshot()
    event = current["outbox"][renewed[0]["event_id"]]
    assert machine.current_event(event)
    assert not machine.current_event(old_event)
    assert event["payload"]["failure_recovery"]["retry_granted"] is False
    assert current["nodes"]["one"] == before["nodes"]["one"]
    assert machine.observe("one") is None


def test_rolled_back_diagnostic_epoch_cannot_reuse_a_delivered_event(tmp_path, monkeypatch):
    machine, store, _, _ = setup(tmp_path)
    monkeypatch.setattr(machine, "_source", lambda state, step: {"call_id": "same"})
    revision = "original"
    monkeypatch.setattr("agents.failure_recovery.diagnostic_revision", lambda tool: revision)
    first = machine.observe("one")
    with json_transaction(store.path) as data:
        data["workflows"]["workflow"]["outbox"][first["event_id"]]["sent"] = True
    revision = "updated"
    second = machine.observe("one")
    revision = "original"
    restored = machine.observe("one")
    outbox = machine.runtime.snapshot()["outbox"]
    assert restored["event_id"] != first["event_id"]
    assert outbox[first["event_id"]]["sent"] is True
    assert not machine.current_event(outbox[first["event_id"]])
    assert not machine.current_event(outbox[second["event_id"]])
    assert machine.current_event(outbox[restored["event_id"]])
    assert not outbox[restored["event_id"]]["sent"]
    assert machine.observe("one") is None
