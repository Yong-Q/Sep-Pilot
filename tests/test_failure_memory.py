import json
from types import SimpleNamespace as Obj

import pytest
from agents import failure_memory as fm, watch_context
from agents.learned_recipes import RecipeLibrary

TOOL = "run_analysis_sandbox"


@pytest.fixture
def scenario(tmp_path):
    state = dict(username="tester", conv_id="one", status="completed", nodes={})
    lib = RecipeLibrary(
        Obj(path=tmp_path / "store"),
        tmp_path / "tester" / "one",
        "tester",
        "one",
        47,
        lambda: True,
    )
    lib._state = lambda conv: state
    result = dict(
        producer=dict(step_id="x", runtime_token="t"),
        ok=True,
        sandbox=dict(os_isolated=True),
        script_sha256="b" * 64,
        correction_attempts=[
            dict(
                error_kind="data_execution_failed",
                diagnostic="No module named PRIVATE",
                script_sha256="a" * 64,
            ),
            dict(exit_code=0, script_sha256="b" * 64),
        ],
    )
    state["nodes"]["x"] = dict(
        contract=dict(tool=TOOL), token="t", status="succeeded", result=result
    )
    delivery = dict(
        username="tester",
        conv_id="one",
        phase="published",
        review_status="verified",
        publication_id="p",
        draft_id="p",
        review_receipt_sha256="r",
        runtime_completed=True,
        native_bindings=[dict(step_id="x", token="t")],
    )
    session = Obj(
        _recipe_library=lib,
        memory=Obj(tool_call_log=[]),
        registry={TOOL: True},
        _evidence_root=lib.root / "evidence",
    )
    watch_context.set_context("tester", "one")
    try:
        yield session, state, delivery, lib
    finally:
        watch_context.clear_context()


def test_corrected_requires_review_and_reuses_only_in_same_account(scenario):
    session, state, delivery, lib = scenario
    assert fm.remember(session, dict(delivery, review_status="pending")) == 1
    path = fm._path(lib)
    assert "PRIVATE" not in path.read_text()

    def counts():
        row = next(iter(json.loads(path.read_text())["rows"].values()))
        return row["failures"], row["corrected"]

    assert counts() == (1, 0)
    assert fm.remember(session, delivery) == 1
    assert fm.remember(session, delivery) == 0
    assert counts() == (1, 1)
    watch_context.set_context("tester", "two")
    cards = [dict(tools={TOOL: True})]
    assert not fm.project_hints(session, {}, cards)

    def switch(epoch):
        other = RecipeLibrary(
            lib.store, lib.root.parent / "two", "tester", "two", epoch, lambda: True
        )
        session._recipe_library = other
        session._evidence_root = other.root / "evidence"
        return fm.project_hints(session, {}, cards)

    assert "reviewed corrections 1" in switch(47)
    assert not switch(48)
    assert not fm.project_hints(session, {}, [])


def test_failed_sandbox_counted_once(scenario):
    session, state, delivery, lib = scenario
    state["nodes"]["x"].update(status="failed", error="data_execution_failed")
    assert fm.remember(session, delivery) == 1
    assert "reviewed corrections 0" in fm.project_hints(
        session, {}, [dict(tools=[TOOL])]
    )
    lib.is_current = lambda: False
    assert not fm.project_hints(session, {}, [dict(tools=[TOOL])])


@pytest.mark.parametrize("invalid", ["token", "script", "source", "scope"])
def test_reject_unproven_corrections(scenario, invalid):
    session, state, delivery, lib = scenario
    if invalid == "token":
        delivery["native_bindings"][0]["token"] = "other"
    if invalid == "script":
        state["nodes"]["x"]["result"]["script_sha256"] = "a" * 64
    if invalid == "source":
        delivery["source_gaps"] = ["file"]
    if invalid == "scope":
        state["username"] = "other"
    assert fm.remember(session, delivery) == int(invalid != "scope")
    if invalid != "scope":
        assert "reviewed corrections 0" in fm.project_hints(
            session, {}, [dict(tools=[TOOL])]
        )


def test_bounded_ignores_external_text_and_stale_session(scenario):
    session, state, delivery, lib = scenario
    rows = {
        TOOL
        + "|"
        + kind
        + "|plain": dict(failures=3, corrected=0, recurrences=0, updated=1)
        for kind in [*fm._HINTS, "run arbitrary command"]
    }
    path = fm._path(lib)
    path.write_text(json.dumps(dict(account=lib.account, rows=rows)))
    hints = fm.project_hints(session, {}, [dict(tools=[TOOL])])
    assert hints.count("observed") == 3 and "arbitrary" not in hints
    assert not fm.project_hints(session, {}, [dict(tools=["other"])])
    path.write_text("invalid")
    assert not fm.project_hints(session, {}, [dict(tools=[TOOL])])


def test_draft_failure_retrieved_without_dag_or_skill_card(scenario):
    session, state, delivery, lib = scenario
    state["nodes"] = {}
    session.registry["propose_workflow_patch"] = True
    session.memory.tool_call_log.append(
        dict(
            call_id="p1",
            failed=True,
            tool="propose_workflow_patch",
            result_preview="schema_validation private source",
        )
    )
    assert fm.remember(session, {}) == 1
    view = fm.project_hints(session, {}, [])
    assert "registered tool schema" in view and "private" not in view
    session.memory.tool_call_log.append(
        dict(tool="propose_workflow_patch", failed=False)
    )
    assert not fm.project_hints(session, {}, [])
    assert fm.signature(TOOL, "No such file or directory: /inputs/table.dat") == "mount"


def test_active_input_shape_takes_precedence_over_generic_card(scenario):
    session, state, _, lib = scenario
    rows = {
        f"{TOOL}|{kind}|{shape}": dict(failures=2, corrected=1, recurrences=0, updated=1)
        for kind, shape in [("dependency", "online"), ("units", "table"), ("mount", "batch")]
    }
    fm._path(lib).write_text(json.dumps(dict(account=lib.account, rows=rows)))
    node = state["nodes"]["x"]
    node["contract"]["arguments"] = {"input_files": ["one.csv"]}
    node.update(status="running")
    cards = [dict(tools=[TOOL])]
    text = fm.project_hints(session, state, cards)
    assert "source headers" in text and text.count("observed") == 1
    node.update(error="ModuleNotFoundError: SECRET")
    text = fm.project_hints(session, state, cards)
    assert text.index("imports") < text.index("source headers")
    assert "SECRET" not in text and "mounts" not in text


def test_timeout_argument_is_not_a_timeout_diagnosis():
    assert fm.signature(TOOL, '{"timeout_seconds":45} file not found') == "path"
    assert fm.signature(TOOL, "timed out waiting for process") == "timeout"
