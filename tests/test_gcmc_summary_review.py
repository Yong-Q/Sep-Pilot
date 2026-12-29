"""A local GCMC summary can be cited only with its current data and producer."""
import copy
from pathlib import Path

import pytest

from agents import registry, workspace
from agents.answer_delivery import source_references, sources_unchanged
from agents.scientific_review import native_result_sources, referenced_native_steps
from tests.test_parallel_workflow import eventually, factory, node
from tests.test_scoped_screening_tools import _write_result


@pytest.fixture
def summary(tmp_path, factory, monkeypatch):
    root = tmp_path / "runs/tester/gcmc-review"
    work = root / "批处理"
    table = root / "analysis/loadings.csv"
    document = table.with_suffix(".md")
    args = dict(work_dir=str(work), gases=["CH4"], output_csv=str(table), output_markdown=str(document))
    contract = node("extract", tool="analyze_gcmc_screening", args=args,
                    outputs=[str(table), str(document)])
    runtime = factory([contract], cid=root.name)
    monkeypatch.setattr(registry, "get_config", lambda: runtime.main.config)
    monkeypatch.setattr(workspace, "get_config", lambda: runtime.main.config)
    _write_result(work, "CH4", "A", 0.1, 0.02)
    _write_result(work, "CH4", "B", 0.2, 0.03)
    runtime.start(1)
    runtime.tick()
    eventually(lambda: runtime.snapshot()["nodes"]["extract"]["status"] in {"succeeded", "failed"}, timeout=10)
    state = runtime.snapshot()
    assert state["nodes"]["extract"]["status"] == "succeeded"
    return root, state


def test_local_summary_reopens_current_inputs_tables_and_checkpoint(summary):
    root, state = summary
    evidence = root / "evidence"
    csv = root / "analysis/loadings.csv"
    for answer in (f"[data]({csv})", "`analysis/loadings.csv`", "`loadings.md`"):
        assert referenced_native_steps(state, evidence, answer) == ["extract"]
        source, = native_result_sources(state, evidence, answer)
        assert source["scientific_acceptance"] is False
        assert source["job_ids"] == []
        assert source["method_facts"]["gcmc_summary"]["row_count"] == 2
        refs = source_references({"payload": {"native_result_sources": [source]}})
        assert len(refs) == 7 and sources_unchanged(refs)
        assert {Path(path).suffix for path, _ in refs} == {".data", ".input", ".csv", ".md", ".json"}
    assert not referenced_native_steps(state, evidence, "`another/loadings.csv`")


@pytest.mark.parametrize("change", ["output", "markdown", "raw", "input", "checkpoint", "plan", "row", "symlink"])
def test_summary_cannot_attest_changed_artifacts_or_stale_producer(summary, change):
    root, state = summary
    state = copy.deepcopy(state)
    current = state["nodes"]["extract"]
    evidence = root / "evidence"
    answer = "`analysis/loadings.csv`"
    assert native_result_sources(state, evidence, answer)
    if change == "plan":
        state["plan_version"] += 1
    elif change == "row":
        current["result"]["rows"][0]["CH4_loading_mol_kg"] = 999
    elif change == "symlink":
        table = root / "analysis/loadings.csv"
        saved = table.rename(root / "original.csv")
        table.symlink_to(saved)
    else:
        target = {
            "output": root / "analysis/loadings.csv",
            "markdown": root / "analysis/loadings.md",
            "raw": root / "批处理/CH4/298K/A/Output/System_0/result.data",
            "input": root / "批处理/CH4/298K/A/simulation.input",
            "checkpoint": Path(current["result_ref"]["checkpoint_path"]),
        }[change]
        data = target.read_bytes()
        target.write_bytes(b"X" + data[1:])
    assert referenced_native_steps(state, evidence, answer) == ["extract"]
    assert not native_result_sources(state, evidence, answer)
