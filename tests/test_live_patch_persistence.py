"""Retain live scheduler ownership across revisions and process restarts."""
import copy

import pytest

from agents.parallel_workflow import WorkflowStore
from agents.state_io import json_transaction
from agents.task_line import TaskLineStore


def node(key, dependencies=None, temperature=298):
    return dict(step_id=key, agent="analyst", tool="run_md_optimize",
                arguments={"temperature": temperature}, depends_on=dependencies or [],
                expected_outputs=[key + ".json"])


def upsert(contract):
    return dict(operation="upsert", step_id=contract["step_id"], node=contract)


@pytest.fixture
def line(tmp_path):
    store = TaskLineStore(tmp_path / "lines.json")
    store.begin_line("case")
    steps = [node("input"), node("job", ["input"]), node("other")]
    store.apply_workflow_patch("case", list(map(upsert, steps)), 0, 1, "initial")
    return store


@pytest.mark.parametrize("status", ["running", "waiting_jobs", "waiting_prerequisite", "prefinish", "uncertain"])
def test_stale_projection_cannot_drop_live_descendant(line, status):
    before = line.get_line("case")
    actual = dict(status=status, token="active", job_ids=["42"])
    with pytest.raises(ValueError, match="live node"):
        line.apply_workflow_patch("case", [upsert(node("input", temperature=310))],
                                  1, 2, "revise", runtime_nodes={"job": actual})
    assert TaskLineStore(line._file).get_line("case") == before


def test_new_attempt_drops_old_job_and_validation_state(line):
    line.upsert_step("case", "job", status="submitted", job_ids=["456"],
                     validation={"chain_status": "waiting"}, effective_arguments={"temperature": 298})
    line.mark_job_done("456", False, "FAILED", failed=True)
    line.apply_workflow_patch("case", [upsert(node("input", temperature=310))], 1, 2, "revise")
    restored = TaskLineStore(line._file)
    current = restored.get_line("case")
    assert current["plan_history"][-1]["steps"][1]["job_states"]["456"]["failed"]
    assert not current["steps"][1].get("effective_arguments")
    restored.upsert_step("case", "job", status="submitted", job_ids=["789"])
    restored.mark_job_done("789", True, "COMPLETED")
    result = restored.get_line("case")["steps"][1]
    assert result["status"] == "completed" and result["done"] is True
    assert set(result["job_states"]) == {"789"}


def test_legacy_extra_failure_cannot_override_current_job(line):
    line.upsert_step("case", "job", status="submitted", job_ids=["789"])
    with line._process_guard():
        line._lines["case"]["steps"][1]["job_states"] = {"456": {"failed": True}}
        line._save()
    line.mark_job_done("789", True, "COMPLETED")
    assert line.get_line("case")["steps"][1]["status"] == "completed"
    line.mark_job_done("789", True, "FAILED", failed=True)
    failed = line.get_line("case")["steps"][1]
    assert failed["status"] == "failed" and not failed["done"]


def test_runtime_activation_checks_ancestors_and_preserves_independent_live_job(tmp_path):
    store = WorkflowStore(tmp_path / "state.json")
    steps = [node("input"), node("middle", ["input"]), node("job", ["middle"]), node("other")]
    store.activate("w", steps, dict(version=1, approved_plan_version=1), "owner", "case")
    with json_transaction(store.path) as data:
        nodes = data["workflows"]["w"]["nodes"]
        for key in ("input", "middle"):
            nodes[key].update(status="succeeded", phase="finish", job_ids=["1"])
        nodes["job"].update(status="waiting_jobs", token="live", job_ids=["42"])
    before = store.snapshot("w")
    revised = copy.deepcopy(steps)
    revised[0]["arguments"]["temperature"] = 310
    goal = dict(version=2, approved_plan_version=2)
    with pytest.raises(ValueError, match="upstream"):
        store.activate("w", revised, goal, "owner", "case")
    assert store.snapshot("w") == before
    steps[-1]["arguments"]["temperature"] = 310
    store.activate("w", steps, goal, "owner", "case", reusable_steps={"input", "middle"})
    after = WorkflowStore(store.path).snapshot("w")
    for key in ("input", "middle", "job"):
        assert after["nodes"][key] == before["nodes"][key]


def test_live_projection_survives_independent_edit_and_restart(line):
    line.upsert_step("case", "job", status="submitted", job_ids=["42"])
    line.mark_job_done("42", False, "RUNNING")
    before = line.get_line("case")["steps"][1]
    line.apply_workflow_patch("case", [upsert(node("other", temperature=311))],
                              1, 2, "independent branch",
                              runtime_nodes={"job": dict(status="waiting_jobs", job_ids=["42"])})
    restored = TaskLineStore(line._file)
    current = restored.get_line("case")["steps"][1]
    assert current == dict(before, plan_version=2)
    restored.mark_job_done("42", True, "COMPLETED")
    assert restored.get_line("case")["steps"][1]["done"]
