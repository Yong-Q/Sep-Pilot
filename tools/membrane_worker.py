"""Run one frozen Sep-Pilot request in a site scientific environment (Python 3.8+)."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time


def checked(path, expected):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Content changed after submission: " + Path(path).name)
    return data


def publish(path, data):
    temporary = path.with_name("." + path.name + ".partial")
    with temporary.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.link(temporary, path)
    temporary.unlink()


def run(spec, work):
    adapter = spec["adapter"]
    config = spec["config"]
    arguments = dict(spec["request"])
    inputs = spec["inputs"]
    for row in inputs + arguments.get("seed_references", []):
        checked(row["cif_path"], row["cif_sha256"])
        if "construction_path" in row:
            checked(row["construction_path"], row["construction_sha256"])
    if adapter == "inverse":
        from membrane_inverse import run as design
        result = design(config, arguments, work)
        for row in result["candidates"]:
            checked(row["cif_path"], row["cif_sha256"])
            row["construction_sha256"] = hashlib.sha256(Path(row["construction_path"]).read_bytes()).hexdigest()
        return result
    if not inputs:
        if not spec.get("parent"):
            raise ValueError("No source for prediction")
        return {"mode": "no_candidates", "count": 0, "inference_performed": False}
    paths = {"cif_paths": [item["cif_path"] for item in inputs]}
    if adapter == "unimof":
        from membrane_unimof import run as predict
        result = predict(config, paths, work)
        rows = result["predictions"]
    elif adapter == "surrogate":
        from membrane_surrogate import run as predict
        if "construction_path" in inputs[0]:
            paths["construction_paths"] = [item["construction_path"] for item in inputs]
        config["workers"] = min(config.get("workers", 2), spec["cpus"])
        if arguments.get("seed_references"):
            paths["seed_references"] = arguments.pop("seed_references")
        result = predict(config, paths, work)
        rows = result["rows"]
        if "design" in arguments:
            from membrane_inverse import screen_fresh
            design = arguments.pop("design")
            result["screening"] = screen_fresh(design, rows, arguments, seed_rows=result.get("seed_rows"))
    else:
        raise ValueError("Unsupported membrane adapter")
    if len(inputs) != len(rows):
        raise ValueError("Incomplete membrane inference")
    for item, row in zip(inputs, rows):
        if item["cif_sha256"] != row["cif_sha256"]:
            raise ValueError("Inference changed the candidate identity")
        row["source_cif"] = item["source"]
        row["name"] = item.get("name", Path(item["source"]).stem)
        if item.get("parent_name"):
            row["parent_name"] = item["parent_name"]
        if item.get("role"):
            row["role"] = item["role"]
    if adapter == "unimof":
        parents = {r["name"]: r for r in rows if r.get("role") == "seed"}
        for row in rows:
            parent = parents.get(row.get("parent_name"))
            if parent and min(row["q_C2H4"], parent["q_C2H4"]) > 0:
                row["q4_retention"] = row["q_C2H4"] / parent["q_C2H4"]
    return result


def main(request, checksum):
    started = time.monotonic()
    spec = json.loads(checked(request, checksum))
    work = request.parent
    job_id = os.environ["SLURM_JOB_ID"]
    for name, sha in spec["sources"].items():
        checked(Path(__file__).with_name(name), sha)
    result = run(spec, work)
    payload = {key: spec[key] for key in ("tool", "owner", "attempt_id", "parent")}
    payload.update(schema_version=1, request_sha256=checksum, job_id=job_id,
                   elapsed_seconds=time.monotonic() - started,
                   physical_validation=False, result=result)
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2).encode()
    publish(work / "membrane_result.json", data)
    print("membrane_result_sha256=" + hashlib.sha256(data).hexdigest(), flush=True)
    publish(work / "job.done", job_id.encode())


if __name__ == "__main__":
    path = Path(sys.argv[1])
    try:
        main(path, sys.argv[2])
    except Exception as error:
        failure = dict(job_id=os.environ.get("SLURM_JOB_ID"), request_sha256=sys.argv[2],
                       exception=type(error).__name__, reason=str(error)[:1200])
        publish(path.parent / "membrane_failure.json", json.dumps(failure).encode())
        raise
