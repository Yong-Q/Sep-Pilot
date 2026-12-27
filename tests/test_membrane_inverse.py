import csv
import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

from tools import membrane_inverse as inverse


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def archive(tmp_path):
    folder = tmp_path / "archive"
    shard = folder / "gpu"
    artifacts = shard / "artifacts"
    build = artifacts / "build"
    cif = build / "candidates" / "child" / "child.cif"
    cif.parent.mkdir(parents=True)
    cif.write_text("data_child")
    record = dict(name="child", cif_path=str(cif), cif_sha256=_sha(cif),
                  status="construction_pass", source_seed="seed", components=["[C]"],
                  canonical_key='["C"]', canonical_linker_smiles=["C"])
    inverse._save(build / "construction.json", {"records": [record]})
    common_gate = dict(q4_min_molL=0.15, D4_log10_min_m2_s=-8.4)
    inverse._save(shard / "campaign.json", dict(rows=[dict(name="seed")], common_gate=common_gate))
    inverse._save(folder / "prepared.json",
                  dict(config_sha256={"gpu": _sha(shard / "campaign.json")}, actual_FW_sha256="fw"))
    baseline = dict(root="seed", parent="seed", name="seed", round=0, operator="",
                    q4=1.0, q6=0.8, logD4=-8, logD6=-8, cif_path="", cif_sha256="")
    child = dict(baseline, name="child", round=1, operator="remove_F", q4=0.8, q6=0.4,
                 logD6=-9, cif_path=str(cif), cif_sha256=_sha(cif))
    path = artifacts / "properties.csv"
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(baseline))
        writer.writeheader()
        writer.writerows([baseline, child])
    inverse._save(shard / "completed.json", dict(properties_sha256=_sha(path)))
    return dict(archive_dir=folder, project_root=tmp_path)


def test_archive_units_and_handoff(archive, tmp_path):
    result = inverse.run(archive, dict(seed="seed"), tmp_path / "out")
    assert result["scanned"] == result["qualified"] == 1
    row, = result["candidates"]
    assert row["adsorption_ratio"] == 2
    assert row["diffusion_ratio"] == 10
    assert row["q4_retention"] == 0.8
    receipt = json.loads(Path(row["construction_path"]).read_text())
    assert receipt["records"][0]["cif_path"] == row["cif_path"]
    assert _sha(Path(row["cif_path"])) == row["cif_sha256"]
    assert Path(row["cif_path"]).is_relative_to(tmp_path / "out")


@pytest.mark.parametrize("request_args", [dict(min_retention=0.81),
                                          dict(min_diffusion_ratio=10.1),
                                          dict(min_adsorption_ratio=2.1)])
def test_each_threshold_can_reject(archive, request_args, tmp_path):
    result = inverse.run(archive, request_args, tmp_path / "out")
    assert result["qualified"] == 0
    assert result["candidates"] == []


def test_better_than_seed_required_even_if_floor_low():
    root = dict(name="seed", round="0", q4=1, q6=0.25, logD4=-8, logD6=-10)
    child = dict(root, round="1", root="seed", q6=0.5)
    thresholds = dict(min_adsorption_ratio=1, min_diffusion_ratio=1, min_retention=0.8)
    gate = dict(q4_min_molL=0.15, D4_log10_min_m2_s=-8.4)
    assert list(inverse._screen([root, child], gate, thresholds, "seed")) == []


@pytest.mark.parametrize("request_args", [dict(seed="unknown"), dict(top_k=True),
                                          dict(min_retention=float("nan")), dict(edit="add_F"),
                                          dict(edit="add_F", seed="seed", top_k=5)])
def test_reject_invalid_requests(archive, request_args, tmp_path):
    with pytest.raises(ValueError):
        inverse.run(archive, request_args, tmp_path / "out")


@pytest.mark.parametrize("path", ["campaign.json", "artifacts/properties.csv",
                                  "artifacts/build/candidates/child/child.cif"])
def test_modified_artifacts_rejected(archive, path, tmp_path):
    (archive["archive_dir"] / "gpu" / path).write_text("modified")
    with pytest.raises(ValueError, match="digest mismatch"):
        inverse.run(archive, {}, tmp_path / "out")


def test_rebuild_cannot_reuse_predictions_for_changed_cif(archive, tmp_path, monkeypatch):
    build = archive["archive_dir"] / "gpu/artifacts/build"
    inverse._save(build / "binding.json", dict(requests=[dict(name="child")]))
    monkeypatch.setattr(inverse, "_build", lambda *args: dict(records=[dict(cif_sha256="changed")],
                                                              failures=[]))
    with pytest.raises(ValueError, match="Fresh inference"):
        inverse.run(archive, dict(rebuild=True), tmp_path / "out")


@pytest.fixture
def design():
    return dict(mode="linker_edit", candidates=[dict(cif_sha256="child", name="child", status="unscored")],
                common_gate=dict(q4_min_molL=0.15, D4_log10_min_m2_s=-8.4),
                seed_metrics=dict(q4=1, D4_m2_s=1e-8, adsorption_ratio=1.4, diffusion_ratio=1.5))


def test_fresh_selection_uses_seed_and_relative_retention(design):
    row = dict(cif_sha256="child", status="scored", q4=1.0, q6=0.5, predicted_logD=[-8, -9])
    result = inverse.screen_fresh(design, [row], {})
    assert result["qualified"] == 1
    assert result["candidates"][0]["diffusion_ratio"] == 10
    assert design["candidates"][0]["status"] == "unscored"
    row.update(q6=0.75, predicted_logD=[-8.2, -9])
    result = inverse.screen_fresh(design, [row], {})
    assert result["qualified"] == 0
    assert result["rejected"][0]["reasons"] == ["adsorption_ratio", "D4_retention"]


def test_unscorable_is_counted_without_inventing_values(design):
    row = dict(cif_sha256="child", status="unscorable")
    result = inverse.screen_fresh(design, [row], {})
    assert result["qualified"] == 0 and result["unscorable"] == 1
    assert result["candidates"] == []


@pytest.mark.parametrize("hashes", [[], ["different"], ["child", "child"]])
def test_exact_one_to_one_identity(design, hashes):
    with pytest.raises(ValueError, match="exactly once"):
        inverse.screen_fresh(design, [dict(cif_sha256=value) for value in hashes], {})


def test_inventory_filter_before_fw(archive, tmp_path, monkeypatch):
    def inventory(project, campaign, edit, limit):
        assert edit == "CF3_to_CH3" and limit is None
        return [{"name": "eligible"}]

    def fw(project, prefix, rows, floor, count):
        assert rows == [{"name": "eligible"}] and floor == -8.4 and count == 2
        return rows, {"eligible": 1}

    monkeypatch.setattr(inverse, "_inventory", inventory)
    monkeypatch.setattr(inverse, "_frank_wolfe", fw)
    result = inverse.run(dict(archive, fw_prefix=tmp_path),
                         dict(list_seeds=True, frank_wolfe=True, edit="CF3_to_CH3", top_k=2),
                         tmp_path / "out")
    assert result["seed_selection"] == "frank_wolfe"
    assert result["seeds"] == [{"name": "eligible"}]
    assert result["candidates"] == []


def test_archived_review_requires_matching_name_and_content(archive):
    folder = archive["archive_dir"] / "verification"
    (folder / "prepared").mkdir(parents=True)
    inverse._save(folder / "prepared/selected.json", [dict(name="child", cif_sha256="match")])
    quality = dict(quality="provisional", directions={"C2H4": [dict(warnings="capped;review")]})
    inverse._save(folder / "result.json", dict(quality=dict(child=quality),
                                              accepted_native_diffusion_gate=False,
                                              actual_joint_validated=False))
    rows = [dict(name="child", cif_sha256=sha) for sha in ("match", "other")]
    inverse._attach_native_review(archive["archive_dir"], rows)
    assert rows[0]["archived_native_review"]["warnings"] == ["capped", "review"]
    assert rows[0]["archived_native_review"]["pair_diffusion_gate"] is False
    assert "archived_native_review" not in rows[1]


@pytest.mark.skipif(not os.getenv("MEMBRANE_INVERSE_CONFIG"), reason="requires site COF campaign")
def test_site_reproduce_illustrated_edit(tmp_path):
    config = json.loads(Path(os.environ["MEMBRANE_INVERSE_CONFIG"]).read_text())

    def site_run(params, directory):
        command = """
import json
import sys
from pathlib import Path
from tools.membrane_inverse import run

args = json.loads(sys.argv[1])
out = Path(sys.argv[2])
result = run(args["config"], args["request"], out)
(out / "result.json").write_text(json.dumps(result))
"""
        subprocess.run([config["python"], "-B", "-c", command,
                        json.dumps(dict(config=config, request=params)), str(directory)],
                       cwd=Path(__file__).resolve().parents[1], check=True, timeout=600)
        return json.loads((directory / "result.json").read_text())

    seed = "tfz+C39+C31+L43_CF3"
    inventory = site_run(dict(list_seeds=True, frank_wolfe=True,
                              edit="CF3_to_CH3", top_k=20), tmp_path / "inventory")
    assert inventory["frank_wolfe"]["steps"] == 64
    assert seed in {row["name"] for row in inventory["seeds"]}
    screen = site_run(dict(seed=seed, min_adsorption_ratio=1.9), tmp_path / "archived")
    archived, = screen["candidates"]
    live = site_run(dict(seed=seed, edit="CF3_to_CH3"), tmp_path / "live")
    edited, = live["candidates"]
    repeat = site_run(dict(seed=seed, edit="CF3_to_CH3"), tmp_path / "repeat")
    rebuilt, = repeat["candidates"]
    assert edited["name"] == archived["name"] == rebuilt["name"]
    assert edited["linker_smiles"] == archived["linker_smiles"]
    assert _sha(Path(edited["cif_path"])) == edited["cif_sha256"]
    assert _sha(Path(rebuilt["cif_path"])) == edited["cif_sha256"]
    assert edited["structure_id"] == rebuilt["structure_id"]
    assert edited["structure_id"] == edited["name"] + "@" + edited["cif_sha256"]
    if edited["cif_sha256"] == archived["cif_sha256"]:
        assert edited["archived_native_review"]["pair_diffusion_gate"] is False
    else:
        # A different orientation must never inherit the archive's evidence.
        assert "archived_native_review" not in edited
        assert "archived_native_review" not in rebuilt
    assert edited["status"] == "unscored"
    reference, = live["seed_references"]
    assert edited["root"] == reference["name"] == seed
    assert _sha(Path(reference["cif_path"])) == reference["cif_sha256"]


@pytest.mark.parametrize("seeds, count", [([], 1), (["a", "a"], 1), (["a"] * 11, 1),
                                          (list("abcdef"), 4), ("seed", 1)])
def test_batch_bounds(archive, tmp_path, seeds, count):
    with pytest.raises(ValueError, match="Batch edits"):
        inverse.run(archive, dict(edit="add_F", seeds=seeds, top_k=count), tmp_path / "out")


def test_edit_batch_handles_duplicate_and_failure(tmp_path, monkeypatch):
    def edit(project, folder, campaign, request, count):
        name = request["seed"]
        references = [dict(name=name)]
        if name == "bad":
            return dict(candidates=[], attempted=0, reason="no_encodable_edit", seed_references=references)
        return dict(candidates=[dict(root=name, name=name, cif_sha256="same")], attempted=1,
                    seed_references=references)

    monkeypatch.setattr(inverse, "_edit", edit)
    names = ["first", "bad", "last"]
    assignments = {name: ({"common_gate": {}}, {}) for name in names}
    batch = inverse._batch_edit(tmp_path, tmp_path, assignments, dict(seeds=names, edit="add_F"), 1)
    assert [row["name"] for row in batch["seed_references"]] == names
    assert batch["seed_count"] == 3 and batch["attempted"] == 2
    assert [row["root"] for row in batch["candidates"]] == ["first"]
    assert [row["reason"] for row in batch["failures"]] == ["no_encodable_edit", "same_cif_in_batch"]


def test_batch_retention_uses_own_seed_and_hash(design):
    candidates = [dict(root=key, name=key, cif_sha256=key) for key in ("a", "b")]
    metrics = design["seed_metrics"]
    batch = dict(mode="linker_edit", candidates=candidates,
                 seed_metrics_by_name={"a": metrics, "b": dict(metrics, q4=2)},
                 common_gate_by_name=dict.fromkeys(("a", "b"), design["common_gate"]))
    rows = [dict(cif_sha256=key, status="scored", q4=1, q6=0.5, predicted_logD=[-8, -9])
            for key in ("b", "a")]
    result = inverse.screen_fresh(batch, rows, {})
    assert result["qualified_names"] == ["a"]
    assert result["rejected"] == [dict(cif_sha256="b", reasons=["q4_retention"])]


def test_seed_reference_is_published_and_checksummed(tmp_path):
    source = tmp_path / "source.cif"
    source.write_text("data_parent")
    parent = dict(name="seed", cif_path=str(source), cif_sha256=_sha(source))
    assert inverse._seed_reference(parent, tmp_path, False) == []
    reference, = inverse._seed_reference(parent, tmp_path, True)
    copy = Path(reference["cif_path"])
    assert copy != source and copy.is_relative_to(tmp_path)
    assert _sha(copy) == parent["cif_sha256"]
    source.write_text("data_changed")
    with pytest.raises(ValueError, match="changed seed CIF"):
        inverse._seed_reference(parent, tmp_path, True)
    with pytest.raises(ValueError, match="Missing"):
        inverse._seed_reference(dict(parent, cif_path=str(tmp_path / "absent.cif")), tmp_path, True)


def test_explicit_archive_fallback_runs_only_after_empty_primary(archive, tmp_path):
    lower = dict(min_adsorption_ratio=1.5, min_diffusion_ratio=1.4, min_retention=.8)
    strict = dict(min_adsorption_ratio=3., min_diffusion_ratio=4., min_retention=.9)
    out = inverse.run(archive, dict(**strict, fallback_thresholds=lower), tmp_path / 'empty')
    assert out['fallback_used'] and out['qualified'] == 1 and out['thresholds'] == lower
    assert out['screening_rounds'] == [
        dict(scanned=1, qualified=0, thresholds=strict),
        dict(scanned=1, qualified=1, thresholds=lower)]
    out = inverse.run(archive, dict(**lower, fallback_thresholds=strict), tmp_path / 'hit')
    assert not out['fallback_used'] and len(out['screening_rounds']) == 1
    assert out['qualified'] == 1 and out['thresholds'] == lower
    out = inverse.run(archive, strict, tmp_path / 'single')
    assert 'screening_rounds' not in out and not out['candidates']


@pytest.mark.parametrize('args', [
    {'fallback_thresholds': {}},
    {'fallback_thresholds': dict(inverse.DEFAULTS, min_retention=True)},
    {'fallback_thresholds': dict(inverse.DEFAULTS, min_diffusion_ratio=float('inf'))},
    {'fallback_thresholds': dict(inverse.DEFAULTS, output_dir='/bad')},
    {'fallback_thresholds': inverse.DEFAULTS, 'list_seeds': True},
    {'fallback_thresholds': inverse.DEFAULTS, 'edit': 'add_F', 'seed': 'seed'},
    {'fallback_thresholds': inverse.DEFAULTS, 'rebuild': True},
])
def test_refuse_malformed_archive_conditions(args):
    from agents.membrane import DESIGN, argument_issues
    assert argument_issues(DESIGN, args)
    with pytest.raises(ValueError):
        inverse._validate(args)


def test_archive_cannot_claim_an_unrequested_or_misreported_second_pass(archive, tmp_path):
    import copy
    from agents.membrane_results import _check_fallback

    args = dict(min_retention=0.95, fallback_thresholds=dict(inverse.DEFAULTS))
    result = inverse.run(archive, args, tmp_path / 'checked')
    _check_fallback(args, result)
    with pytest.raises(ValueError):
        _check_fallback({}, result)
    for key, value in [('qualified', 1), ('scanned', 2), ('thresholds', {})]:
        altered = copy.deepcopy(result)
        altered['screening_rounds'][0][key] = value
        with pytest.raises(ValueError):
            _check_fallback(args, altered)
    with pytest.raises(ValueError):
        _check_fallback(args, dict(result, candidates=[]))
