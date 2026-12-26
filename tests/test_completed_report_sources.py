import hashlib
import json
from pathlib import Path

import pytest

from agents.report_authoring import _digest
from agents.scientific_review import native_result_sources, referenced_native_steps, verified_evidence_family
from agents.workflow_patch import execution_contract


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def completed(tmp_path):
    owner = dict(username="user", conv_id="case")
    root = tmp_path / "user/case"
    evidence = root / "evidence"
    nodes = {}

    def record(step, agent, tool, params, result, checkpoint):
        call_id = tool.replace("_", "")
        path = evidence / (call_id + ".json")
        raw = json.dumps(result)
        call = dict(call_id=call_id, time=1, tool=tool, agent=agent, params=params,
                    failed=False, result=raw)
        _save(path, call)
        row = dict(call, result_preview=raw[:500], result_sha256=hashlib.sha256(raw.encode()).hexdigest(),
                   evidence_path=str(path))
        _save(checkpoint, dict(owner=dict(owner, step_id=step), checkpoint_at=2,
                               memory=dict(tool_call_log=[row])))
        return dict(call_id=call_id, evidence_path=str(path), checkpoint_path=str(checkpoint))

    def node(step, tool, agent, params, result):
        contract = dict(step_id=step, agent=agent, arguments=params, tool=tool,
                        depends_on=params.get("source_steps", []))
        ref = record(step, agent, tool, params, result, root / "workers" / step / "session_checkpoint.json")
        nodes[step] = dict(token=step + "token", status="succeeded", phase="finish", job_ids=[],
                           contract=contract, tool_returned=True, result=result, result_ref=ref)
        return ref

    data = root / "data.json"
    _save(data, {"value": 1})
    ref = node("data", "read_file", "analyst", dict(path=str(data)), {"ok": True})
    source = dict(step_id="data", token="datatoken", call_id=ref["call_id"], attempt_id=None,
                  execution_fingerprint=None, source_sha256=_sha(Path(ref["evidence_path"])),
                  contract_sha256=_digest(execution_contract(nodes["data"]["contract"])))
    output = root / "result.md"
    output.write_text("Local scientific report")
    packet_sha = "a" * 64
    args = dict(phase="author", packet_sha256=packet_sha, report_step="report", report_token="reporttoken")
    stage = dict(native_stage="report_author", draft={"blocks": []}, scientific_acceptance=False,
                 packet_sha256=packet_sha)
    identifier = hashlib.sha256(b"report-stage:report:reporttoken:author").hexdigest()[:24]
    author = record("report", "communicator", "report_model_stage", args, stage,
                    root / "workers" / identifier / "session_checkpoint.json")
    draft = _digest(stage["draft"])
    proof = dict(schema_version=1, mode="source_numeric", source_packet_sha256=packet_sha,
                 draft_sha256=draft, original_draft_sha256=draft, report_sha256=_sha(output),
                 author_call_id=author["call_id"], independent_review_performed=False)
    result = dict(proof, status="authored_verified", scientific_acceptance=False, review_mode="source_numeric",
                  output_path=str(output), output_files=[str(output)], report_file=str(output),
                  validation_receipt=dict(proof, proof_sha256=_digest(proof)), source_steps=["data"],
                  source_receipts=[source], data_sources=[dict(path=data.name, sha256=_sha(data))])
    node("report", "generate_scientific_report", "communicator",
         dict(output_path=str(output), source_steps=["data"]), result)
    nodes["report"]["artifacts"] = {str(output): dict(size=output.stat().st_size)}
    goal = dict(approved_nodes=[n["contract"] for n in nodes.values()], execution_authorized=True,
                version=1, approved_plan_version=1)
    return dict(owner, nodes=nodes, plan_version=1, goal_contract=goal), evidence, output


def test_local_report_delivery_has_readable_source_without_claiming_physics(completed):
    state, evidence, output = completed
    assert referenced_native_steps(state, evidence, str(output)) == ["report"]
    item, = native_result_sources(state, evidence, str(output))
    assert item["job_ids"] == [] and item["method_facts"] == {}
    assert not item["typed_scientific_facts_available"] and not item["scientific_acceptance"]
    assert item["artifact_observations"][0]["sha256"] == _sha(output)
    request = {"path": item["path"]}
    assert verified_evidence_family("read_file", request, request, [item], evidence) == "native_results"
    assert native_result_sources(state, evidence, "unrelated") == []


@pytest.mark.parametrize("change", ["step", "producer", "source", "token", "owner", "content", "data",
                                     "symlink", "checkpoint", "stage", "plan", "job", "pending"])
def test_stale_local_source_never_closes_review_gap(completed, change):
    state, evidence, output = completed
    report = state["nodes"]["report"]
    if change == "step":
        state["nodes"]["data"]["token"] = "other"
    elif change == "producer":
        Path(report["result_ref"]["evidence_path"]).write_text("{}")
    elif change == "source":
        Path(state["nodes"]["data"]["result_ref"]["evidence_path"]).write_text("{}")
    elif change == "token":
        report["token"] = "other"
    elif change == "owner":
        state["username"] = "other"
    elif change == "content":
        output.write_text("X" * output.stat().st_size)
    elif change == "data":
        (evidence.parent / "data.json").write_text("{}")
    elif change == "symlink":
        target = output.rename(output.with_suffix(".copy"))
        output.symlink_to(target)
    elif change == "checkpoint":
        Path(report["result_ref"]["checkpoint_path"]).write_text("{}")
    elif change == "stage":
        (evidence / "reportmodelstage.json").write_text("{}")
    elif change == "plan":
        state["plan_version"] += 1
    elif change == "job":
        report["job_ids"] = ["123"]
    elif change == "pending":
        report["status"] = "prefinish"
    assert native_result_sources(state, evidence, str(output)) == []



@pytest.fixture
def completed_figure(tmp_path):
    from tests.test_report_native_bridge import fixture

    root, source, image, state, *_ = fixture(tmp_path)
    nodes = state["nodes"]
    owner = dict(username="owner", conv_id="conv")
    for key in ("raw", "figure"):
        node = nodes[key]
        node.update(phase="finish", tool_returned=True, job_ids=[])
        ref = node["result_ref"]
        path = Path(ref["evidence_path"])
        call = json.loads(path.read_text())
        if key == "figure":
            result = node["result"]
            result.update(scientific_acceptance=False, output_dir=str(image.parent),
                          output_files=[str(image)])
            result["source_receipts"][0]["source_sha256"] = _sha(Path(nodes["raw"]["result_ref"]["evidence_path"]))
            call["result"] = result
        raw = json.dumps(call["result"])
        call.update(time=1, agent="analyst", result=raw)
        _save(path, call)
        recorded = dict(call, evidence_path=str(path), result_preview=raw[:500],
                        result_sha256=hashlib.sha256(raw.encode()).hexdigest())
        _save(Path(ref["checkpoint_path"]), dict(owner=dict(owner, step_id=key), checkpoint_at=2,
                                                memory=dict(tool_call_log=[recorded])))
    state["goal_contract"].update(execution_authorized=True, approved_plan_version=1,
                                  approved_nodes=[node["contract"] for node in nodes.values()])
    return state, root / "evidence", source, image


def test_figure_delivery_only_attests_visual_identity(completed_figure):
    state, evidence, _, image = completed_figure
    item, = native_result_sources(state, evidence, str(image))
    assert referenced_native_steps(state, evidence, str(image)) == ["figure"]
    assert item["step_id"] == "figure" and item["job_ids"] == []
    assert item["scientific_acceptance"] is False and not item["typed_scientific_facts_available"]
    observation, = item["artifact_observations"]
    assert observation["sha256"] == _sha(image) and observation["visual_review"] == "verified"
    visual = state["nodes"]["figure"]["result"]["visual_review"]
    assert observation["review_evidence_sha256"] == _sha(evidence / (visual["call_id"] + ".json"))


@pytest.mark.parametrize("change", ["image", "source", "owner", "token", "review", "review_owner"])
def test_figure_mutations_leave_source_gap(completed_figure, change):
    state, evidence, source, image = completed_figure
    node = state["nodes"]["figure"]
    if change == "image":
        image.write_bytes(b"X" * image.stat().st_size)
    elif change == "source":
        source.write_bytes(b"X" * source.stat().st_size)
    elif change == "owner":
        state["username"] = "other"
    elif change == "token":
        node["token"] = "changed"
    elif change == "review":
        review = node["result"]["visual_review"]
        _save(evidence / (review["call_id"] + ".json"), {})
    elif change == "review_owner":
        identifier = hashlib.sha256(b"report-stage:figure:figuretoken:visual").hexdigest()[:24]
        checkpoint = evidence.parent / "workers" / identifier / "session_checkpoint.json"
        data = json.loads(checkpoint.read_text())
        data["owner"]["username"] = "other"
        _save(checkpoint, data)
    assert native_result_sources(state, evidence, str(image)) == []
