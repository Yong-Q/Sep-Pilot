"""The scientific owner can page through a bound file without changing finish authority."""
import hashlib
import json
from types import SimpleNamespace

import pytest

from agents.owner_review_diagnostics import ReviewFailure
from agents.scientific_owner_runner import run_owner_review
from agents.session import SessionMemory
from agents.workflow_review_stage import _digest
from agents import watch_context


@pytest.fixture
def review(tmp_path, monkeypatch):
    scope = tmp_path / "owner" / "review"
    scope.mkdir(parents=True)
    path = scope / "result.json"
    path.write_bytes("first\r\n第二行\r\nthird\r\n".encode())
    owner = dict(username="owner", conv_id="review")
    monkeypatch.setattr(watch_context, "get_context", lambda: owner)
    contract = dict(step_id="screen", agent="analyst", tool="ml_membrane_design")
    binding = dict(**owner, workflow_id="workflow", step_id="screen", token="token",
                   attempt_id="attempt", producer_call_id="producer", dossier_call_id="dossier",
                   contract_sha256=_digest(contract), job_ids=["1"], allowed_read_paths=[str(path)],
                   goal_version=1, plan_version=1)
    event = dict(kind="worker_scientific_owner_review",
                 payload=dict(review_binding=binding, review_contract=contract))
    inspected = dict(binding, status="inspected", read_only=True, contract=contract,
                     owner=["owner", "review"], source_execution_call_id="producer")

    def run(*windows):
        actor = SimpleNamespace(_evidence_root=scope / "evidence", current_agent=None,
                                memory=SessionMemory(), messages=[], _checkpoint=lambda _: None,
                                _interrupt_requested=lambda: False, _on_workflow_result_inspect=lambda _: inspected)

        def respond(role):
            if len(actor.messages) == 1:
                return SimpleNamespace(content=[
                    SimpleNamespace(type="tool_use", id=str(i), name="read_file",
                                    input={"path": str(path), **params})
                    for i, params in enumerate(windows)])
            return SimpleNamespace(content=[SimpleNamespace(type="text", text="Inspection only")])

        actor._call_api = respond
        receipt = run_owner_review(actor, event, control_valid=lambda: True)
        assert receipt["finish_request"] is None
        return [json.loads(call["result"]) for call in receipt["evidence_calls"] if call["tool"] == "read_file"]

    return path, run


def test_owner_reads_bound_result_with_public_paging_parameters(review):
    path, run = review
    full, page, truncated, beyond = run(
        dict(offset=0, limit=0, max_chars=16000), dict(offset=1, limit=1),
        dict(offset=1, limit=2, max_chars=2), dict(offset=4))
    assert full["content"] == path.read_text() and not full["partial"]
    assert page["content"] == "第二行" and page["total_lines"] == 3
    assert page["partial"] and not page["truncated"]
    assert truncated["content"] == "第二" and truncated["chars"] == 2
    assert truncated["partial"] and truncated["truncated"]
    assert "error" in beyond and "content" not in beyond
    for item in (full, page, truncated):
        assert item["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert item["sha256_scope"] == "source_file"
        assert item["read_only"] is True


def test_owner_read_rejects_unbound_paths_or_unexpected_arguments(review):
    path, run = review
    replies = run({"path": str(path.parent / "other")}, {"offset": False},
                  {"limit": "1"}, {"max_chars": -1}, {"other": True})
    assert all(item["blocked"] and "content" not in item for item in replies)


def test_display_window_does_not_bypass_file_byte_limit(review):
    path, run = review
    path.write_bytes(b"x" * (2 * 1024**2 + 1))
    with pytest.raises(ReviewFailure):
        run(dict(limit=1, max_chars=5))


def test_default_character_limit_is_visible_in_returned_window(review):
    path, run = review
    path.write_text("x" * 20001)
    item, = run({})
    assert len(item["content"]) == 20000
    assert item["partial"] and item["truncated"]


def test_short_windows_still_charge_the_entire_source_against_review_budget(review):
    path, run = review
    path.write_bytes(b"x" * (2 * 1024**2))
    with pytest.raises(ReviewFailure) as failure:
        run(*[{"max_chars": 1}] * 5)
    assert failure.value.code == "evidence_invalid"


def test_owner_page_cannot_follow_replaced_symlink(review):
    path, run = review
    other = path.with_name("unbound")
    path.rename(other)
    path.symlink_to(other)
    with pytest.raises(OSError):
        run({"offset": 0, "limit": 1})
