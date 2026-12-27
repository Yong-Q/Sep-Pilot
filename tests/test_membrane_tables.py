import json

import pytest

from agents import report_authoring as report
from agents.membrane import DESIGN, RESULT, SURROGATE, UNIMOF
from agents.plot_input_adapter import catalogue
from tests.test_report_native_bridge import authored, fixture, sha


def packet_for(tmp_path, tool, result, *, figure=False, change=False):
    root, _, _, state, attest, producer, _, add = fixture(tmp_path)
    owner = dict(username="owner", conv_id="conv")
    folder = root / "worker"
    folder.mkdir()
    source = folder / RESULT
    source.write_text(json.dumps(dict(schema_version=1, owner=owner, job_id="21", tool=tool,
                                      physical_validation=False, attempt_id="mlattempt", result=result)))
    # The submission directory may also contain private input bindings and logs.
    row = producer("ml", tool, {"output_dir": str(folder)}, {"job_id": "21"},
                   {str(folder): {"files": [[str(folder / "membrane_request.json")]]}})
    row["job_ids"] = ["21"]
    facts = dict(root=str(folder), sources=[dict(path=str(source), sha256=sha(source))])
    row["validation_dossier"] = {"method_facts": {"membrane_native": facts}}
    if change:
        source.write_text("{}")
    add("analysis", ["ml"])
    if figure:
        state["nodes"]["analysis"]["contract"].update(tool="generate_result_figures", agent="analyst")
    packet = report.build_result_packet(root, owner, state, "analysis", attest=attest)
    return packet, source


def unimof():
    return dict(model="Uni-MOF", predictions=[
        dict(name="parent", role="seed", q_C2H4=2.0, q_C2H6=1.0, adsorption_ratio=2.0),
        dict(name="child", parent_name="parent", q_C2H4=1.6, q_C2H6=1.0, adsorption_ratio=1.6,
             q4_retention=0.8),
        dict(name="invalid", q_C2H4=-0.1, q_C2H6=1.0, adsorption_ratio=None,
             rejection_reason="nonpositive_predicted_uptake")])


def test_paired_uptake_report_and_json_pointer(tmp_path):
    packet, source = packet_for(tmp_path, UNIMOF, unimof())
    table, = packet["tables"]
    assert table["sha256"] == sha(source)
    assert table["row_count"] == 3
    seed, child, invalid = table["rows"]
    assert child["parent_name"] == seed["name"] and seed["role"] == "seed"
    assert child["role"] == "candidate"
    assert child["q4_retention"] == 0.8 and seed["q4_retention"] is None
    assert invalid["adsorption_ratio"] is None
    block = dict(kind="measurement", table_id="T1", row_selector={"name": "child"},
                 columns=["q_C2H4", "q4_retention"])
    _, bindings, _ = report._measurement_block(packet, block)
    assert [b["unit"] for b in bindings] == ["mol/L", "dimensionless"]
    _, fact, _ = report._fact_block(packet, dict(kind="fact", source_id=table["source_id"],
                                  document_id=table["document_id"],
                                  pointer=table["row_sources"][1]["pointer"] + "/q4_retention"))
    assert fact["value"] == 0.8 and fact["source_sha256"] == sha(source)
    text = report.render_validated_draft(packet, dict(blocks=[block, dict(kind="table", table_id="T1")]))
    assert "mol/L" in text and "dimensionless" in text and r"nonpositive\_predicted\_uptake" in text
    assert report.sources_unchanged(packet["root"], packet)
    published = report.publish_report(packet["root"], source.parent.parent / "analysis.md",
                                      packet, authored(packet))
    binding, = published["native_table_bindings"]
    assert binding["sha256"] == sha(source)
    assert binding["row_sources"][1]["pointer"] == "/result/predictions/1"
    source.write_text("{}")
    assert not report.sources_unchanged(packet["root"], packet)


def test_figure_reads_one_whole_original_json(tmp_path):
    packet, source = packet_for(tmp_path, UNIMOF, unimof(), figure=True)
    entry, = catalogue(packet)
    assert entry["format"] == "json" and entry["sha256"] == sha(source)
    assert entry["format_hints"]["row_pointers"] == ["/result/predictions"]
    assert entry["format_hints"]["units"]["q_C2H4"] == "mol/L"
    assert not packet["tables"]


def test_verified_result_digest_required(tmp_path):
    with pytest.raises(ValueError, match="changed"):
        packet_for(tmp_path, UNIMOF, unimof(), change=True)


def test_directional_rows_and_screening_joined_by_content(tmp_path):
    result = dict(gases=["C2H4", "C2H6"], directions=["a", "b", "c"], rows=[
        dict(name="rejected", cif_sha256="one", status="unscorable", reason="encoding"),
        dict(name="accepted", cif_sha256="two", status="scored", predicted_logD=[-8, -9],
             predicted_direction_logD=[[-7, -8, -9], [-8, -9, -10]], D4_m2_s=1e-8, D6_m2_s=1e-9)],
        screening=dict(candidates=[dict(cif_sha256="two", D4_retention=0.9)],
                       rejected=[dict(cif_sha256="one", reasons=["encoding"])],
                       native_reviews={"accepted": dict(quality="provisional", warnings=["cap"],
                                                       pair_diffusion_gate=False, pair_joint_validated=False)}))
    packet, _ = packet_for(tmp_path, SURROGATE, result)
    table, = packet["tables"]
    first, second = table["rows"]
    assert first["reasons"] == "encoding" and first["D4_retention"] is None
    assert second["logD_C2H6_c"] == -10 and second["D4_retention"] == 0.9
    assert table["column_units"]["D4_m2_s"] == "m²/s"
    text = report.render_validated_draft(packet, dict(blocks=[dict(kind="table", table_id="T1",
                                                                    columns=["name", "D4_m2_s"])]))
    assert "archived native diffusion gate" in text and "cap" in text


def test_complete_design_output_including_failures(tmp_path):
    result = dict(mode="linker_edit", candidates=[dict(name=f"edit{i}", root="parent") for i in range(17)],
                  seed_references=[dict(name="parent")], seed_metrics_by_name={"parent": dict(q4=1.0)},
                  failures=[dict(root="parent", status="construction_failure", reason="assembly")])
    packet, _ = packet_for(tmp_path, DESIGN, result)
    seeds, products, failures = packet["tables"]
    assert seeds["rows"][0]["q4"] == 1.0
    assert products["row_count"] == 17
    assert failures["rows"][0]["reason"] == "assembly"


@pytest.mark.parametrize('figure', [False, True])
def test_archive_retention_is_reported_without_claiming_matched_conditions(tmp_path, figure):
    payload = dict(mode='archive_screen', candidates=[dict(name='child', root='parent',
                   q4_retention=0.91, D4_retention=1.12)], matched_diffusion_condition_claim=False)
    packet, _ = packet_for(tmp_path, DESIGN, payload, figure=figure)
    item, = catalogue(packet)
    basis = item['format_hints']['retention_basis']
    assert basis['kind'] == 'reported_archive_fields'
    from agents.figure_visual_review import source_contract
    observed = source_contract(packet, [item], [item['id']])
    assert observed['sources'][0]['retention_basis'] == basis


@pytest.mark.parametrize('paired', [True, False])
def test_unimof_retention_needs_actual_parent_prediction(tmp_path, paired):
    payload = unimof()
    if not paired:
        payload['predictions'] = payload['predictions'][1:]
    packet, _ = packet_for(tmp_path, UNIMOF, payload, figure=True)
    item, = catalogue(packet)
    basis = item['format_hints']['retention_basis']
    assert basis['paired_rows'] == ([1] if paired else [])
