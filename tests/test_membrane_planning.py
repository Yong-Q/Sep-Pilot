"""Compile mixed research DAGs without submitting jobs or reading model bundles."""
import copy

import pytest

from agents.membrane import DESIGN, RESULT, SURROGATE, UNIMOF
from agents.registry import get_registry
from agents.workflow_compiler import compile_dataflow_bindings, compile_workflow_changes
from agents.workflow_patch import WorkflowContractError


def step(name, tool, dependencies=(), **arguments):
    node = dict(step_id=name, tool=tool, agent="analyst", arguments=arguments,
                depends_on=list(dependencies))
    return dict(operation="upsert", step_id=name, node=node)


def plan(base, *changes, existing=()):
    compiled = compile_workflow_changes(changes, get_registry(), base, base / "runs/u/c", existing)
    return {item["step_id"]: item["node"] for item in compiled.changes}


def inventory(name="inventory", count=5):
    return step(name, DESIGN, list_seeds=True, edit="remove_F", top_k=count)


def test_parallel_inference_selects_structures_only(tmp_path):
    changes = [inventory(), step("edit", DESIGN, ["inventory"], edit="remove_F", seed_count=3),
               step("score", SURROGATE, ["edit"], min_retention=.8),
               step("crosscheck", UNIMOF, ["edit"])]
    original = copy.deepcopy(changes)
    nodes = plan(tmp_path, *reversed(changes))
    assert changes == original
    assert nodes["edit"]["arguments"]["input_path"] == nodes["inventory"]["expected_outputs"][0]
    for name in ("score", "crosscheck"):
        assert nodes[name]["arguments"]["input_path"] == nodes["edit"]["expected_outputs"][0]


def test_generated_default_output_dir_is_resolvable_in_placeholder(tmp_path):
    edit = step("edit", DESIGN, ["inventory"], edit="remove_F",
                input_path="{inventory.output_dir}/" + RESULT)
    nodes = plan(tmp_path, inventory(), edit)
    assert nodes["edit"]["arguments"]["input_path"] == nodes["inventory"]["expected_outputs"][0]


def test_upsert_from_typed_unchanged_producer(tmp_path):
    prior = plan(tmp_path, inventory())["inventory"]
    prior["expected_outputs"] = [dict(kind="file", path=RESULT)]
    edit = step("edit", DESIGN, ["inventory"], edit="remove_F", input_path="{inventory.output_dir}/" + RESULT)
    assert plan(tmp_path, edit, existing=[prior])["edit"]["arguments"]["input_path"].endswith(RESULT)


@pytest.mark.parametrize("tool", [SURROGATE, UNIMOF])
@pytest.mark.parametrize("binding", ["implicit", "literal", "explicit"])
def test_inventory_cannot_be_scored(tmp_path, tool, binding):
    score = step("score", tool, ["inventory"])
    if binding == "explicit":
        score["node"]["input_bindings"] = {"input_path": dict(step_id="inventory", output_index=0)}
    if binding == "literal":
        score["node"]["arguments"]["input_path"] = "{inventory.output_dir}/" + RESULT
    with pytest.raises(WorkflowContractError) as error:
        plan(tmp_path, inventory(), score)
    assert "inventory" in str(error.value.details) and not error.value.details["executed"]


@pytest.mark.parametrize("options, issue", [
    (dict(seed_count=3, seed_rank=4), "inventory top_k"),
    (dict(seed_count=6, top_k=4), "20 total edits"),
])
def test_impossible_edit_budget_fails_before_dispatch(tmp_path, options, issue):
    edit = step("edit", DESIGN, ["inventory"], edit="remove_F", **options)
    with pytest.raises(WorkflowContractError) as error:
        plan(tmp_path, inventory(count=6 if "top_k" in options else 5), edit)
    assert issue in error.value.details["next_action"]


def test_ambiguous_sources_need_explicit_selection(tmp_path):
    score = step("score", UNIMOF, ["a", "b"])
    changes = [step("a", DESIGN), step("b", DESIGN), score]
    with pytest.raises(WorkflowContractError) as error:
        plan(tmp_path, *changes)
    assert len(error.value.details["binding_candidates"]) == 2
    score["node"]["input_bindings"] = {"input_path": dict(step_id="b", output_index=0)}
    nodes = plan(tmp_path, *changes)
    assert nodes["score"]["arguments"]["input_path"] == nodes["b"]["expected_outputs"][0]


def test_thresholds_require_fresh_edits(tmp_path):
    with pytest.raises(WorkflowContractError) as error:
        plan(tmp_path, step("archive", DESIGN), step("score", SURROGATE, ["archive"], min_retention=.8))
    assert "fresh edit" in error.value.details["next_action"]


def test_independent_prediction_cif_and_named_seed(tmp_path):
    nodes = plan(tmp_path, inventory(), step("edit", DESIGN, ["inventory"], seed="seed", edit="add_F"),
                 step("score", UNIMOF, ["edit"], input_path="own.cif"))
    assert "input_path" not in nodes["edit"]["arguments"]
    assert nodes["score"]["arguments"]["input_path"].endswith("own.cif")


@pytest.mark.parametrize("tool", ["run_pore_analysis", "extract_features", "run_pacman_charge"])
@pytest.mark.parametrize("batch", [False, True])
def test_structure_consumers_accept_single_or_batch_and_ignore_metadata(tmp_path, tool, batch):
    upstream = step("source", "write_file", path=str(tmp_path / "source.txt"), content="data")
    path = str(tmp_path / ("structures" if batch else "single.cif"))
    output = dict(kind="directory", pattern="*.cif", path=path) if batch else path
    upstream["node"]["expected_outputs"] = [output, str(tmp_path / "evidence.json")]
    changes = compile_dataflow_bindings([upstream, step("consumer", tool, ["source"])],
                                        get_registry(), tmp_path, tmp_path)
    assert changes[1]["node"]["arguments"] == {"cif_dir" if batch else "cif_path": path}


def test_screening_consumes_csv_only(tmp_path):
    upstream = step("source", "write_file", path=str(tmp_path / "source.txt"), content="data")
    csv = str(tmp_path / "labels.csv")
    upstream["node"]["expected_outputs"] = [str(tmp_path / "notes.md"), csv]
    screen = step("screen", "analyze_cdft_screening", ["source"], cif_dir=str(tmp_path / "structures"),
                  output_csv=str(tmp_path / "screened.csv"), output_dir=str(tmp_path / "screened"))
    changes = compile_dataflow_bindings([upstream, screen], get_registry(), tmp_path, tmp_path)
    assert changes[1]["node"]["arguments"]["data_csv"] == csv



def test_metadata_file_cannot_supply_a_structure_directory(tmp_path):
    metadata = step("info", "write_file", path=str(tmp_path / "note.json"), content="{}")
    metadata["node"]["expected_outputs"] = [str(tmp_path / "note.json")]
    with pytest.raises(WorkflowContractError) as error:
        compile_dataflow_bindings([metadata, step("db", "build_mof_database", ["info"])],
                                  get_registry(), tmp_path, tmp_path)
    assert error.value.details["binding_candidates"] == []


def test_two_structure_sources_require_explicit_selection(tmp_path):
    source = step("source", "write_file", path=str(tmp_path / "a.cif"), content="data_A")
    source["node"]["expected_outputs"] = [str(tmp_path / "a.cif"), str(tmp_path / "b.cif")]
    consumer = step("features", "extract_features", ["source"])
    with pytest.raises(WorkflowContractError) as error:
        compile_dataflow_bindings([source, consumer], get_registry(), tmp_path, tmp_path)
    assert len(error.value.details["binding_candidates"]) == 2
    consumer["node"]["input_bindings"] = {"cif_path": {"step_id": "source", "output_index": 1}}
    bound = compile_dataflow_bindings([source, consumer], get_registry(), tmp_path, tmp_path)
    assert bound[1]["node"]["arguments"]["cif_path"] == str(tmp_path / "b.cif")


@pytest.mark.parametrize('edit', ['remove_F', 'CF3_to_CH3', 'add_F'])
def test_downstream_edit_filters_fresh_inventory_before_submission(tmp_path, edit):
    source = step('seeds', DESIGN, list_seeds=True, frank_wolfe=True, top_k=2)
    consumer = step('build', DESIGN, ['seeds'], edit=edit, seed_count=2)
    compiled = compile_workflow_changes([consumer, source], get_registry(), tmp_path, tmp_path/'runs/u/c')
    assert compiled.changes[1]['node']['arguments']['edit'] == edit
    assert 'edit' not in source['node']['arguments']
    assert any(entry.get('source') == 'downstream_edit_requirement' and entry['value'] == edit
               for entry in compiled.defaults_applied)


def test_inventory_filter_cannot_change_existing_or_override_incompatible_selection(tmp_path):
    unfiltered = step('seeds', DESIGN, list_seeds=True)
    a = step('a', DESIGN, ['seeds'], edit='remove_F')
    b = step('b', DESIGN, ['seeds'], edit='add_F')
    with pytest.raises(WorkflowContractError):
        plan(tmp_path, unfiltered, a, b)
    with pytest.raises(WorkflowContractError):
        plan(tmp_path, inventory('seeds'), b)
    existing = plan(tmp_path, unfiltered)['seeds']
    assert set(plan(tmp_path, a, existing=[existing])) == {'a'}
    assert 'edit' not in existing['arguments']


def test_owned_receipt_flows_into_sandbox_without_expanding_python(tmp_path):
    source = step("screen", DESIGN, top_k=2)
    root = tmp_path / 'runs/u/c'
    script = "print(f'{value}')"
    consumer = step('reduce', 'run_analysis_sandbox', ['screen'], script=script,
        input_files=[dict(input_id='J1', format='json', path='{screen.output_dir}/' + RESULT)],
        output_dir='{session}/summaries', declared_outputs=[dict(name='table.csv', format='csv')])
    consumer['node']['expected_outputs'] = ['{session}/summaries/artifacts/table.csv']
    compiled = plan(tmp_path, source, consumer)
    args = compiled['reduce']['arguments']
    assert args['script'] == script
    assert args['input_files'][0]['path'] == compiled['screen']['expected_outputs'][0]
    from agents.parallel_workflow import resources_for
    assert {'mode': 'read', 'key': 'path:' + args['input_files'][0]['path']} in resources_for(
        compiled['reduce'], tmp_path, root)
    for invalid in ('{unknown.output_dir}/source.json', '../other/source.json', '/tmp/other.json'):
        consumer['node']['arguments']['input_files'][0]['path'] = invalid
        with pytest.raises(WorkflowContractError):
            plan(tmp_path, source, consumer)
