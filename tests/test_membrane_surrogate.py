import hashlib
import json

import pytest

from tools import membrane_surrogate as surrogate


def test_staged_cifs_bind_by_content_in_requested_order(tmp_path):
    paths = []
    entries = []
    for i in range(2):
        path = tmp_path / f"staged_{i}.cif"
        path.write_text(f"data_{i}")
        paths.append(str(path))
        entries.append(dict(name=f"design_{i}", cif_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            status="construction_pass", components=[str(i)], source_seed="seed", canonical_key="[]"))
    construction = tmp_path / "construction.json"
    construction.write_text(json.dumps({"records": entries}))
    request = dict(cif_paths=paths[::-1], construction_paths=[str(construction)])
    records = surrogate._inputs(request)
    assert [r["construction_name"] for r in records] == ["design_1", "design_0"]
    request["construction_paths"] *= 2
    assert surrogate._inputs(request) == records
    construction.write_text(json.dumps({"records": entries * 2}))
    with pytest.raises(ValueError, match="exactly one"):
        surrogate._inputs(request)
    construction.write_text(json.dumps({"records": entries}))
    path.write_text("data_changed")
    with pytest.raises(ValueError, match="exactly one"):
        surrogate._inputs(request)


def test_cif_only_transport_has_no_adsorption_claim(tmp_path, monkeypatch):
    path = tmp_path / "material.cif"
    path.write_text("data_material")

    def transport(config, records, root, output_dir):
        return dict(kind="surrogate", physical_validation=False, checkpoint_sha256="pinned", rows=[
            dict(name=r["name"], cif_sha256=r["cif_sha256"], checkpoint_sha256="pinned",
                 predicted_logD=[-8, -10], predicted_direction_logD=[[-8] * 3, [-10] * 3])
            for r in records])

    monkeypatch.setattr(surrogate, "_transport", transport)
    result = surrogate.run(dict(project_root=str(tmp_path)), dict(cif_paths=[str(path)]), tmp_path)
    assert not result["physical_validation"]
    assert result["rows"][0]["diffusion_ratio"] == 100
    assert "adsorption_ratio" not in result["rows"][0]


def test_transport_result_cannot_cross_bind():
    with pytest.raises(ValueError, match="Mismatched"):
        surrogate._merge([dict(name="same", cif_sha256="new")],
                         dict(kind="surrogate", physical_validation=False, rows=[dict(name="same", cif_sha256="stale")]))


def test_failed_construction_is_rejected_even_if_cif_matches(tmp_path):
    cif = tmp_path / "input.cif"
    cif.write_text("data_failed")
    receipt = tmp_path / "construction.json"
    receipt.write_text(json.dumps(dict(records=[
        dict(cif_sha256=hashlib.sha256(cif.read_bytes()).hexdigest(), status="construction_failed")])))
    with pytest.raises(ValueError, match="successful PORMAKE"):
        surrogate._inputs(dict(cif_paths=[str(cif)], construction_path=str(receipt)))


def test_unscorable_candidate_skips_transport_and_keeps_reason(tmp_path, monkeypatch):
    cif = tmp_path / "design.cif"
    cif.write_text("data_design")
    receipt = tmp_path / "construction.json"
    entry = dict(cif_sha256=hashlib.sha256(cif.read_bytes()).hexdigest(), name="original",
                 source_seed="seed", canonical_key="[]", components=["a"], status="construction_pass")
    receipt.write_text(json.dumps(dict(records=[entry])))

    def reject(records, root, output):
        records[0].update(status="unscorable", reason="nonpositive", q4=None, q6=None)
        return {}

    monkeypatch.setattr(surrogate, "_adsorption", reject)
    result = surrogate.run(dict(project_root=str(tmp_path)),
                           dict(cif_paths=[str(cif)], construction_path=str(receipt)), tmp_path)
    row, = result["rows"]
    assert row["name"] == "original"
    assert row["reason"] == "nonpositive"
    assert "diffusion_ratio" not in row
    assert "transport_checkpoint_sha256" not in result


def test_rescore_uses_staged_cif_and_pinned_graph_without_archived_properties(tmp_path, monkeypatch):
    def write(path, data):
        path.write_text(json.dumps(data))
        return hashlib.sha256(path.read_bytes()).hexdigest()

    edited = tmp_path / "edited.cif"
    edited.write_bytes(b"edited")
    receipt = tmp_path / "construction.json"
    entry = dict(status="construction_pass", name="child", source_seed="origin",
                 components=["edit"], canonical_key="[]", cif_sha256=hashlib.sha256(b"edited").hexdigest())
    write(receipt, {"records": [entry]})
    pins, references = {}, []
    for shard in ("left", "right"):
        folder = tmp_path / shard
        folder.mkdir()
        path = folder / "renamed.cif"
        path.write_bytes(shard.encode())
        ref = dict(name=f"parent-{shard}", cif_path=str(path),
                   cif_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        references.append(ref)
        baseline = folder / "baseline.json"
        parent = dict(ref, source_seed="origin", components=[shard], canonical_key="[]",
                      q4=999, predicted_logD=[1, 1])
        digest = write(baseline, {"scored": [parent]})
        pins[shard] = write(folder / "campaign.json", dict(
            read_only_baseline=str(baseline), source_pins={str(baseline): digest}))
    write(tmp_path / "prepared.json", dict(config_sha256=pins))
    config = dict(project_root=str(tmp_path), campaign=str(tmp_path / "left/campaign.json"))
    request = dict(cif_paths=[str(edited)], construction_path=str(receipt),
                   seed_references=references[::-1])

    def adsorption(records, root, folder):
        assert [r["components"] for r in records] == [["edit"], ["right"], ["left"]]
        for row in records:
            assert "q4" not in row and "predicted_logD" not in row
            row.update(q4=0.3, q6=0.2, status="scored")
        return {}

    def transport(config, records, root, folder):
        assert len(records) == len({r["name"] for r in records}) == 3
        return dict(kind="surrogate", physical_validation=False, checkpoint_sha256="model", rows=[
            dict(name=r["name"], cif_sha256=r["cif_sha256"], checkpoint_sha256="model",
                 predicted_logD=[-8, -9], predicted_direction_logD=[[-8] * 3, [-9] * 3])
            for r in records])

    monkeypatch.setattr(surrogate, "_adsorption", adsorption)
    monkeypatch.setattr(surrogate, "_transport", transport)
    result = surrogate.run(config, request, tmp_path)
    assert [r["name"] for r in result["rows"]] == ["child"]
    assert [r["name"] for r in result["seed_rows"]] == ["parent-right", "parent-left"]
    assert all(r["q4"] == 0.3 and r["D4_m2_s"] == 1e-8 for r in result["seed_rows"])
    with pytest.raises(ValueError, match="Duplicate seed"):
        surrogate._seed_inputs(config, references * 2)
    path.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="archived graph"):
        surrogate._seed_inputs(config, references)
    baseline.write_text("{}")
    with pytest.raises(ValueError, match="archive binding"):
        surrogate._seed_inputs(config, references)


def test_retry_reopens_native_reader_only_once_for_timestamp_drift(monkeypatch):
    from unittest.mock import Mock

    monkeypatch.setattr(surrogate.time, "sleep", lambda seconds: None)
    drift = ValueError("raw array changed during checksum verification: global_topology")
    transient = Mock(side_effect=[drift, {"records": []}])
    assert surrogate._predict_with_stable_cache(transient, "features") == {"records": []}
    assert transient.call_count == 2
    persistent = Mock(side_effect=drift)
    with pytest.raises(ValueError, match="raw array changed"):
        surrogate._predict_with_stable_cache(persistent, "features")
    assert persistent.call_count == 2
    corrupt = Mock(side_effect=ValueError("raw array checksum mismatch: global_topology"))
    with pytest.raises(ValueError, match="checksum mismatch"):
        surrogate._predict_with_stable_cache(corrupt, "features")
    assert corrupt.call_count == 1
