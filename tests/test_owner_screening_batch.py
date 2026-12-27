"""Bind small screening batches before the first owner model call."""
import copy
import hashlib
import json
from types import SimpleNamespace

import pytest

from agents import watch_context
from agents.membrane import DESIGN, RESULT
from agents.owner_review_diagnostics import ReviewFailure
from agents.scientific_owner_runner import _prefetch_screening_batch, run_owner_review
from agents.session import SessionMemory
from agents.workflow_review_stage import _digest


@pytest.fixture
def screening(tmp_path):
    root = tmp_path / "owner" / "case"
    root.mkdir(parents=True)
    path = root / RESULT
    owner = dict(username="owner", conv_id="case")
    contract = dict(step_id="screen", agent="analyst", tool=DESIGN)
    binding = dict(**owner, workflow_id="workflow", step_id="screen", token="token",
                   attempt_id="attempt", producer_call_id="producer", dossier_call_id="dossier",
                   contract_sha256=_digest(contract), job_ids=["1"], allowed_read_paths=[str(path)],
                   goal_version=1, plan_version=1)
    rows = [dict(name=f"test_{i}", adsorption_ratio=i + 1.2, diffusion_ratio=1.4,
                 D4_retention=.85, q4_retention=.88) for i in range(8)]
    path.write_text(json.dumps(dict(tool=DESIGN, owner=owner, attempt_id="attempt", job_id="1",
                                    physical_validation=False, result=dict(candidates=rows))))
    source = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  size=path.stat().st_size)
    facts = dict(tool=DESIGN, root=str(root), summary={"mode": "archive_screen"}, count=8,
                 sample=rows[:3], sources=[source, dict(path=str(root / "x.cif"), size=20000)])
    inspected = dict(binding, status="inspected", read_only=True, contract=contract,
                     owner=list(owner.values()), source_execution_call_id="producer",
                     method_facts=dict(membrane_native=facts))
    dossier = dict(verdict="pass", method_facts=inspected["method_facts"], diagnostic_excerpts=[
        dict(path=RESULT, text="partial JSON"),
        dict(path="x.cif", text="# Geometry-preserving serializer; caveat\n" + "123 " * 1200),
        dict(path="logs", text="historical data only")])
    event = dict(kind="worker_scientific_owner_review", payload=dict(
        review_binding=binding, review_contract=contract, validation_dossier=dossier))
    return root, inspected, event


def test_owner_receives_all_returned_rows_before_requesting_finish(screening, monkeypatch):
    root, inspected, event = screening
    before = copy.deepcopy(event)
    monkeypatch.setattr(watch_context, "get_context", lambda: dict(username="owner", conv_id="case"))
    actor = SimpleNamespace(_evidence_root=root / "evidence", current_agent=None, memory=SessionMemory(),
                            messages=[], _checkpoint=lambda _: None, _interrupt_requested=lambda: False,
                            _on_workflow_result_inspect=lambda _: inspected)

    def respond(role):
        assert len(actor.messages) == 1
        packet = json.loads(actor.messages[0]["content"].split("\n", 1)[1])
        batch = packet["returned_batch"]
        assert batch["scope"] == "returned_batch_only"
        assert [r["name"] for r in batch["rows"]] == [f"test_{i}" for i in range(8)]
        assert batch["rows"][4]["q4_retention"] == .88
        cif, log = packet["validation_dossier"]["diagnostic_excerpts"]
        assert cif["partial"] and "caveat" in cif["text"] and len(cif["text"]) < 1500
        assert log["text"] == "historical data only"
        return SimpleNamespace(content=[SimpleNamespace(type="tool_use", name="finish_workflow_node", id="1",
            input=dict(step_id="screen", evidence_call_ids=[packet["inspection_call_id"]],
                       conclusion="All eight returned rows were available for this engineering fixture."))])

    actor._call_api = respond
    receipt = run_owner_review(actor, event, control_valid=lambda: True)
    assert receipt["status"] == "finish_requested" and not receipt["applied"]
    assert [call["tool"] for call in receipt["evidence_calls"]] == ["inspect_workflow_result", "finish_workflow_node"]
    assert event == before


@pytest.mark.parametrize("change", ["unbound", "failure", "other_mode", "already_complete", "oversized"])
def test_ineligible_batch_preserves_diagnostics(screening, change):
    root, inspected, event = screening
    allowed = {str(root / RESULT)}
    dossier = event["payload"]["validation_dossier"]
    facts = inspected["method_facts"]["membrane_native"]
    if change == "unbound":
        allowed.clear()
    elif change == "failure":
        dossier["failed_items"] = ["invalid candidate"]
    elif change == "other_mode":
        facts["summary"]["mode"] = "linker_edit"
    elif change == "already_complete":
        facts["count"] = 3
    else:
        facts["sources"][0]["size"] = 1024**2 + 1
    before = copy.deepcopy(dossier)
    assert _prefetch_screening_batch(root, allowed, inspected, dossier) is None
    assert dossier == before


def test_prefetch_rejects_source_change(screening):
    root, inspected, event = screening
    path = root / RESULT
    path.write_text(path.read_text().replace("test_4", "edit_4"))
    with pytest.raises(ReviewFailure) as failure:
        _prefetch_screening_batch(root, {str(path)}, inspected, event["payload"]["validation_dossier"])
    assert failure.value.code == "evidence_invalid"
