"""Score realized COFs with the site's frozen two-gas membrane surrogates."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def _absolute(value):
    path = Path(value)
    if not path.is_absolute():
        raise ValueError("Expected an absolute path")
    return path.resolve(strict=True)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _inputs(request):
    paths = request["cif_paths"]
    if not isinstance(paths, list) or not paths:
        raise ValueError("cif_paths must be a nonempty list")
    receipts = request.get("construction_paths", [])
    if "construction_path" in request:
        if receipts:
            raise ValueError("Specify only one construction receipt format")
        receipts = [request["construction_path"]]
    if not isinstance(receipts, list) or len(receipts) not in (0, 1, len(paths)):
        raise ValueError("Supply one construction receipt or one per CIF")

    records = []
    by_receipt = {}
    for index, value in enumerate(paths):
        path = _absolute(value)
        if path.suffix.lower() != ".cif":
            raise ValueError("Expected a CIF file")
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        record = dict(cif_path=str(path), cif_sha256=sha, name=f"cof_{index:05d}")
        if receipts:
            receipt = _absolute(receipts[index if len(receipts) > 1 else 0])
            if receipt not in by_receipt:
                index_by_hash = defaultdict(list)
                for entry in _read(receipt)["records"]:
                    index_by_hash[entry["cif_sha256"]].append(entry)
                by_receipt[receipt] = index_by_hash
            matches = by_receipt[receipt][sha]
            if len(matches) != 1:
                raise ValueError(f"Expected exactly one construction record for CIF {index}")
            entry = matches[0]
            if entry.get("status") != "construction_pass":
                raise ValueError("A successful PORMAKE construction is required")
            record.update({key: entry[key] for key in ("source_seed", "canonical_key", "components")})
            record["construction_name"] = entry["name"]
            record["construction_path"] = str(receipt)
        records.append(record)
    return records


def _pinned_json(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Changed seed archive binding: {path.name}")
    return json.loads(data)


def _seed_inputs(config, references):
    """Read the linker graph only. Recompute every numeric endpoint from the staged CIF."""
    if not isinstance(references, list) or not references:
        raise ValueError("Expected a nonempty seed reference list")
    names = {item["name"] for item in references}
    if len(names) != len(references):
        raise ValueError("Duplicate seed reference")
    campaign = _absolute(config["campaign"])
    archive = campaign.parent.parent
    pins = _read(archive / "prepared.json")["config_sha256"]
    if campaign != archive / campaign.parent.name / "campaign.json" or campaign.parent.name not in pins:
        raise ValueError("Unknown seed campaign")
    graphs = {}
    for shard, digest in pins.items():
        settings = _pinned_json(archive / shard / "campaign.json", digest)
        baseline = settings["read_only_baseline"]
        data = _pinned_json(_absolute(baseline), settings["source_pins"][baseline])
        for entry in data["scored"]:
            name = entry["name"]
            if name not in names:
                continue
            if name in graphs:
                raise ValueError("Ambiguous archived seed")
            graphs[name] = entry

    records = _inputs({"cif_paths": [ref["cif_path"] for ref in references]})
    for index, (ref, record) in enumerate(zip(references, records)):
        entry = graphs.get(ref["name"])
        if (entry is None or ref["cif_sha256"] != record["cif_sha256"]
                or entry["cif_sha256"] != record["cif_sha256"]):
            raise ValueError("Seed reference does not match the archived graph and CIF")
        record.update(name=f"seed_{index:05d}", construction_name=entry["name"],
                      source_seed=entry["source_seed"], components=entry["components"],
                      canonical_key=entry["canonical_key"], role="seed")
    return records


def _adsorption(records, root, output_dir):
    sys.path.insert(0, str(root))
    try:
        from inverse_design.audited_adsorption import AuditedAdsorptionBridge, score_audited
        bridge = AuditedAdsorptionBridge(device="cpu")
        groups = defaultdict(list)
        for record in records:
            groups[record["source_seed"]].append(record)
        for index, (seed, group) in enumerate(groups.items()):
            evidence = output_dir / f"adsorption_{index:05d}.json"
            if evidence.exists():
                raise FileExistsError(evidence)
            predictions = score_audited(group, seed, bridge=bridge, evidence_path=evidence)["rows"]
            if len(predictions) != len(group):
                raise ValueError("Missing adsorption prediction")
            for record, prediction in zip(group, predictions):
                if prediction["name"] != record["name"] or prediction["source_seed"] != seed:
                    raise ValueError("Mismatched adsorption prediction")
                record.update(adsorption_evidence=str(evidence), status=prediction["status"],
                              q4=prediction["q4"], q6=prediction["q6"])
                if prediction["status"] == "scored":
                    record["adsorption_ratio"] = prediction["q4"] / prediction["q6"]
                else:
                    record["reason"] = prediction["reason"]
        conditions = {key: value for key, value in bridge.conditions.items() if key != "source_config"}
        return dict(adsorption_checkpoint_sha256=bridge.provenance["model_sha256"],
                    adsorption_conditions=conditions, uptake_unit="mol/L")
    finally:
        sys.path.pop(0)


def _predict_with_stable_cache(predict, *args, **kwargs):
    # NFS can settle timestamps while the native reader hashes freshly written
    # arrays. Reopen the dataset once so every checksum and stat runs again.
    try:
        return predict(*args, **kwargs)
    except ValueError as error:
        if not str(error).startswith("raw array changed during checksum verification:"):
            raise
        time.sleep(0.25)
        return predict(*args, **kwargs)


def _transport_worker(request_path):
    # Feature preparation spawns child processes. Keep this entry point import-safe.
    from unittest.mock import patch
    from graph_vext.al_v2 import model_adapter
    from inverse_design.population_design import postcif_transport, realized_material

    class StableCacheAdapter(model_adapter.ModelAdapter):
        def predict(self, *args, **kwargs):
            return _predict_with_stable_cache(super().predict, *args, **kwargs)

    job = _read(request_path)
    protocol = dict(recipe=job["recipe"], target="frozen_CIF_transport_surrogate")
    records = [realized_material.register(row, protocol) for row in job["records"]]
    with patch.object(model_adapter, "ModelAdapter", StableCacheAdapter):
        postcif_transport.score(records, job["recipe"], request_path.parent / "transport",
                                workers=job["workers"], device=job["device"])


def _transport(config, records, root, output_dir):
    job_path = output_dir / "transport_request.json"
    recipe = _read(_absolute(config["campaign"]))["recipe"]
    with job_path.open("x") as f:
        json.dump(dict(records=records, recipe=recipe, workers=config.get("workers", 2),
                       device=config.get("device", "cpu")), f)
    env = dict(os.environ, PYTHONPATH=str(root), PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([str(_absolute(config["transport_python"])), "-B", str(Path(__file__).resolve()),
                    str(job_path)], cwd=root, env=env, check=True)
    return _read(output_dir / "transport" / "predictions.json")


def _merge(records, predictions):
    if predictions.get("kind") != "surrogate" or predictions.get("physical_validation") is not False:
        raise ValueError("Expected a frozen transport prediction")
    rows = predictions["rows"]
    if len(rows) != len(records):
        raise ValueError("Missing transport prediction")
    for record, row in zip(records, rows):
        if (record["name"] != row["name"] or record["cif_sha256"] != row["cif_sha256"]
                or row["checkpoint_sha256"] != predictions["checkpoint_sha256"]):
            raise ValueError("Mismatched transport prediction")
        log4, log6 = row["predicted_logD"]
        record.update(predicted_logD=row["predicted_logD"],
                      predicted_direction_logD=row["predicted_direction_logD"],
                      D4_m2_s=10 ** log4, D6_m2_s=10 ** log6,
                      diffusion_ratio=10 ** (log4 - log6), status="scored")


def run(config: dict, request: dict, output_dir: Path) -> dict:
    """Use only site-configured code and checkpoints, never paths supplied as model inputs."""
    root = _absolute(config["project_root"])
    records = _inputs(request)
    output_dir = output_dir.resolve()
    output_dir.mkdir(exist_ok=True, parents=True)
    result = dict(kind="surrogate", physical_validation=False, gases=["C2H4", "C2H6"],
                  logD_unit="log10(D / (m²/s))", directions=["a", "b", "c"], rows=records)
    if "seed_references" in request:
        if "source_seed" not in records[0]:
            raise ValueError("Seed comparisons require candidate construction receipts")
        result["seed_rows"] = _seed_inputs(config, request["seed_references"])
        records = records + result["seed_rows"]
    if "source_seed" in records[0]:
        result.update(_adsorption(records, root, output_dir))
    eligible = [row for row in records if row.get("status", "scored") == "scored"]
    if eligible:
        predictions = _transport(config, eligible, root, output_dir)
        _merge(eligible, predictions)
        result["transport_checkpoint_sha256"] = predictions["checkpoint_sha256"]
    for record in records:
        record["name"] = record.pop("construction_name", Path(record["cif_path"]).stem)
        record.pop("components", None)
    return result


if __name__ == "__main__":
    _transport_worker(Path(sys.argv[1]))
