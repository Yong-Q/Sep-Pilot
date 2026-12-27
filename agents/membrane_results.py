"""Verify membrane receipts without importing adapters or deserializing weights."""
from __future__ import annotations

import json
import math
from pathlib import Path

from .membrane import ADAPTERS, DESIGN, RESULT, SURROGATE, UNIMOF, check_job
from .ml_dataset import digest, owner, read_owned
from .recovery import result_object


def _verify_rows(tool, result, inputs):
    if tool == DESIGN:
        if result.get("mode") not in {"seed_inventory", "archive_screen", "archive_rebuild", "linker_edit"}:
            raise ValueError("Unknown design operation")
        return result["seeds"] if result["mode"] == "seed_inventory" else result["candidates"]
    if not inputs and result.get("mode") == "no_candidates" and result.get("inference_performed") is False:
        return []
    rows = result["rows" if tool == SURROGATE else "predictions"]
    if not inputs or [row["cif_sha256"] for row in rows] != [item["cif_sha256"] for item in inputs]:
        raise ValueError("Predictions do not match submitted CIFs")
    for row in rows:
        if tool == SURROGATE:
            if row.get("status") != "scored":
                if not row.get("reason"):
                    raise ValueError("Missing rejected candidate reason")
                continue
            if not math.isclose(row["D4_m2_s"] / row["D6_m2_s"], row["diffusion_ratio"]):
                raise ValueError("Inconsistent diffusivity ratio")
            if "q4" not in row:
                continue
            first, second = row["q4"], row["q6"]
        else:
            first, second = row["q_C2H4"], row["q_C2H6"]
        if min(first, second) <= 0:
            if not row.get("rejection_reason") or row.get("adsorption_ratio") is not None:
                raise ValueError("Nonpositive uptake cannot establish a gas ratio")
        elif not math.isclose(first / second, row["adsorption_ratio"]):
            raise ValueError("Inconsistent uptake ratio")
    return rows


def verify(root, node):
    receipt = result_object(node["result"])
    work = Path(receipt["work_dir"])
    tool = node["contract"]["tool"]
    request_raw, request_fact = read_owned(root, work / "membrane_request.json")
    raw, result_fact = read_owned(root, work / RESULT)
    request = json.loads(request_raw)
    payload = json.loads(raw)
    job_id = str(receipt["job_id"])
    expected = owner_payload(root, node)
    if (any(payload[key] != value or request[key] != value for key, value in expected.items())
            or request["adapter"] != ADAPTERS[tool] or payload["job_id"] != job_id
            or payload["physical_validation"] is not False or payload["schema_version"] != 1
            or request_fact["sha256"] != receipt["request_sha256"]
            or payload["request_sha256"] != request_fact["sha256"]
            or payload["parent"] != request["parent"]
            or list(map(str, node["job_ids"])) != [job_id]
            or work != Path(node["contract"]["arguments"]["output_dir"])):
        raise ValueError("Membrane output does not match the current submission")
    sources = [request_fact, result_fact]
    marker, marker_fact = read_owned(root, work / "job.done")
    if marker.decode().strip() != job_id:
        raise ValueError("Completion marker belongs to another job")
    sources.append(marker_fact)
    if request["parent"]:
        _, fact = read_owned(root, request["parent"]["path"])
        if fact != request["parent"]:
            raise ValueError("Upstream design changed")
        sources.append(fact)
    result = payload["result"]
    rows = _verify_rows(tool, result, request["inputs"])
    references = request['request'].get('seed_references', [])
    if references:
        _verify_rows(tool, {'rows': result['seed_rows']}, references)
    if not isinstance(rows, list) or len(rows) > (30 if tool == UNIMOF else 20):
        raise ValueError("Invalid membrane result batch")
    for row in request["inputs"] + references + result.get("candidates", []) + result.get("seed_references", []):
        for key in ("cif", "construction"):
            if key + "_path" not in row:
                continue
            _, fact = read_owned(root, row[key + "_path"])
            if fact["sha256"] != row[key + "_sha256"]:
                raise ValueError("Candidate artifact changed after submission")
            sources.append(fact)
    summary = {k: v for k, v in result.items() if k not in {"rows", "candidates", "predictions", "seeds"}}
    if "screening" in summary:
        summary["screening"] = {k: v for k, v in summary["screening"].items() if k != "candidates"}
    return dict(tool=tool, root=str(work), read_only=True, physical_validation=False,
                count=len(rows), summary=summary, sample=rows[:3], sources=sources)


def inspect(runtime, state, step, binding):
    from .parallel_workflow import same_scientific_contract

    root = runtime.root
    node = state["nodes"][step]
    goal = state["goal_contract"]
    contract = node["contract"]
    approved = [item for item in goal["approved_nodes"] if item["step_id"] == step]
    if (node["status"] not in {"prefinish", "succeeded"} or len(approved) != 1
            or not same_scientific_contract(contract, approved[0])
            or not goal["execution_authorized"] or goal["approved_plan_version"] != state["plan_version"]
            or not node.get("jobs_confirmed_terminal") or not node.get("tool_returned")):
        raise ValueError("Membrane task has no completed, approved attempt")
    facts = verify(root, node)
    if facts != node["validation_dossier"]["method_facts"]["membrane_native"]:
        raise ValueError("Membrane evidence changed since validation")
    ref = node["result_ref"]
    raw, producer = read_owned(root, root / "evidence" / (ref["call_id"] + ".json"))
    call = json.loads(raw)
    job_id = str(node["job_ids"][0])
    job = binding["jobs"][job_id]
    check_job(dict(job, job_id=job_id), {**owner_payload(root, node), "job_id": job_id}, Path(facts["root"]))
    ledger = binding["ledger"]
    if (call["call_id"] != ref["call_id"] or call["failed"] or call["tool"] != contract["tool"]
            or call["params"] != (node.get("effective_arguments") or contract["arguments"])
            or result_object(call["result"]) != result_object(node["result"])
            or ledger["attempt_id"] != node["attempt_id"] or ledger["tool"] != contract["tool"]
            or list(map(str, ledger["job_ids"])) != [job_id] or job["recovery_key"] != node["recovery_key"]):
        raise ValueError("Membrane producer, job and recovery records disagree")
    return dict(status="inspected", read_only=True, no_resubmission=True,
                workflow_id=runtime.workflow_id, owner=[runtime.username, runtime.conv_id],
                step_id=step, token=node["token"], attempt_id=node["attempt_id"],
                job_ids=node["job_ids"], goal_version=goal["version"], plan_version=state["plan_version"],
                contract=contract, source_execution_call_id=ref["call_id"],
                source_execution_sha256=producer["sha256"], provenance_sha256=digest(facts),
                method_facts={"membrane_native": facts}, scientific_acceptance_unchanged=True)


def owner_payload(root, node):
    return dict(owner=owner(root), tool=node["contract"]["tool"], attempt_id=node["attempt_id"])


def reviewed_batch(root, node, facts):
    """Supply the full returned batch to the reviewer without changing the sealed dossier."""
    from .membrane_tables import _values, sealed_result
    path, expected = sealed_result(root, node)
    raw, current = read_owned(root, Path(path), limit=1024 * 1024)
    if current["sha256"] != expected or current not in facts["sources"]:
        raise ValueError("Membrane result changed after publication")
    payload = json.loads(raw)
    result = payload["result"]
    if (payload["owner"] != owner(root) or payload["attempt_id"] != node["attempt_id"]
            or payload["tool"] != node["contract"]["tool"] or payload["physical_validation"] is not False
            or payload["job_id"] != str(node["job_ids"][0]) or facts["tool"] != payload["tool"]):
        raise ValueError("Membrane result owner or attempt mismatch")
    fields = {DESIGN: "candidates", UNIMOF: "predictions", SURROGATE: "rows"}
    key = "seeds" if result.get("mode") == "seed_inventory" else fields[payload["tool"]]
    rows = result.get(key, [])
    if len(rows) != facts["count"] or len(rows) > 30 or rows[:3] != facts["sample"]:
        raise ValueError("Inconsistent result count or sample")
    values = [_values(row) for row in rows]
    if len(json.dumps(values, ensure_ascii=False)) > 24000:
        return None
    return dict(**current, scope="returned_batch_only", field=key, rows=values)


def delivery_view(state, goal, root):
    """A bounded final-answer view for completed design and prediction graphs."""
    if (not root or state.get("status") != "completed" or state.get("user_paused")
            or state.get("goal_contract") != goal or goal.get("approved_plan_version") != state.get("plan_version")
            or not goal.get("execution_authorized") or owner(root) != {k: state.get(k) for k in owner(root)}):
        return None
    nodes = state.get("nodes", {})
    if not 1 <= len(nodes) <= 16:
        return None
    allowed = {*ADAPTERS, "generate_scientific_report", "generate_result_figures", "run_analysis_sandbox"}
    if any(node.get("status") != "succeeded" or node["contract"].get("tool") not in allowed
           for node in nodes.values()):
        return None
    if not any(node["contract"]["tool"] in ADAPTERS for node in nodes.values()):
        return None
    from .scientific_review import native_result_sources
    sources = {source["step_id"]: source for source in native_result_sources(state, root / "evidence")}
    records = []
    for step, node in nodes.items():
        contract = node["contract"]
        if contract.get("report_role") == "fragment":
            continue
        source = sources.get(step)
        if not source:
            return None
        record = dict(step=step, tool=contract["tool"], job_ids=source["job_ids"])
        if contract["tool"] in ADAPTERS:
            facts = verify(root, node)
            if facts != source["method_facts"].get("membrane_native"):
                return None
            path = Path(facts["root"]) / RESULT
            raw, current = read_owned(root, path)
            if current not in facts["sources"]:
                return None
            result = json.loads(raw)["result"]
            # Keep every scientific row. Remove local path repetition from the
            # request copy only. The original receipt and its hash stay intact.
            for field in ("candidates", "rows", "predictions", "seed_references", "seed_rows"):
                for row in result.get(field, []):
                    for key in ("cif_path", "construction_path", "adsorption_evidence", "source_cif"):
                        row.pop(key, None)
            record.update(result=result, result_file=str(path))
        elif contract["tool"] == "run_analysis_sandbox":
            # Limit the direct answer path to fully visible text artifacts derived
            # from verified native results. Otherwise leave the normal tool loop intact.
            deps = contract.get("depends_on", [])
            artifacts = source.get("artifact_observations", [])
            if (not deps or not artifacts or any("untrusted_data" not in a for a in artifacts)
                    or any(not sources.get(d) or nodes[d]["contract"]["tool"] not in ADAPTERS for d in deps)):
                return None
            inputs = {str(Path(sources[d]["method_facts"]["membrane_native"]["root"]) / RESULT) for d in deps}
            if inputs != {item["path"] for item in source.get("input_sources", [])}:
                return None
            record.update(artifacts=artifacts, source_steps=deps, scientific_acceptance=False)
        else:
            record["artifacts"] = [item["path"] for item in source["artifact_observations"]]
        records.append(record)
    packet = dict(goal=goal["original_goal"], current_goal=goal["active_goal"],
                  directives=goal["directives"], records=records)
    if len(json.dumps(packet, ensure_ascii=False)) > 90000:
        return None
    return packet
