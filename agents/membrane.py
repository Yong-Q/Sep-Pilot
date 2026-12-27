"""Contracts and Slurm dispatch for site-owned C2 separation models.

The web process never imports a model package. Only a reviewed DAG attempt can
start a worker. All scientific data paths are resolved before dispatch.
"""
from __future__ import annotations

from difflib import get_close_matches
import hashlib
import json
import os
from pathlib import Path
import shlex

from .ml_dataset import immutable_bytes, owner as root_owner, read_owned
from .watch_context import get_context

DESIGN = "ml_membrane_design"
SURROGATE = "ml_membrane_surrogate"
UNIMOF = "ml_unimof_predict"
ADAPTERS = {DESIGN: "inverse", SURROGATE: "surrogate", UNIMOF: "unimof"}
RESULT = "membrane_result.json"
TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
LIMITS = ("min_adsorption_ratio", "min_diffusion_ratio", "min_retention")
PATH = {"type": "string", "minLength": 1}
EDIT = ["C_to_N", "N_to_C", "O_to_S", "S_to_O", "add_F", "remove_F", "CF3_to_CH3"]


def schemas():
    descriptions = {
        DESIGN: "COF C2H4/C2H6 inverse design. Screen archived predictions with two gas ratios, parent retention and floors. For user-specified fallback criteria on zero matches, include fallback_thresholds in the original design node. The tool evaluates the second stage only when the entire archive has zero hits, keeping both counts and the selected rows in one result. Optional rebuild verifies PORMAKE identity. For new designs supply seed + edit, or select from a seed inventory via input_path + edit. list_seeds optionally uses Frank-Wolfe. New edits need subsequent scoring. Archive mode reads the configured campaign automatically. The result.candidates array includes name, root, adsorption_ratio, diffusion_ratio, q4_retention and D4_retention. Archive ratios must also meet parent floors and campaign gates. Native order minimizes capacity_loss before comparing gas ratios. For extra columns or a CSV, bind the owned result JSON to a downstream run_analysis_sandbox node.",
        SURROGATE: "Frozen directional diffusion from one CIF, or both graph uptake and transport from a design result. Applies retention gates to new edits. Report uncertainty in pressure and force field.",
        UNIMOF: "Run the 39-feature Uni-MOF C2 checkpoint on a CIF or a design result. Equimolar C2H4/C2H6, 298 K nominal 1 bar, mol/L. Keep separate from graph-model predictions.",
    }
    thresholds = {key: {"type": "number", "exclusiveMinimum": 0} for key in LIMITS}
    design = {
        "list_seeds": {"type": "boolean"}, "frank_wolfe": {"type": "boolean"},
        "seed": dict(PATH, maxLength=256), "edit": {"type": "string", "enum": EDIT},
        "rebuild": {"type": "boolean", "description": "Archive replay only. Fresh edits always rebuild and provide seed metrics and parent CIFs."},
        "include_seed": {"type": "boolean", "description": "Edit mode only. Also export reference CIFs for paired Uni-MOF inference (default true)."},
        "top_k": {"type": "integer", "minimum": 1, "maximum": 20, "description": "Inventory/archive count or 1..4 proposals per seed for fresh edits. Default 3, or 1 per seed for batch edits."},
        "input_path": dict(PATH, description="Seed inventory membrane_result.json. Use with edit."),
        "seed_count": {"type": "integer", "minimum": 1, "maximum": 10, "description": "Number of inventory seeds to edit. Requires input_path. top_k is per seed, total <=20."},
        "seed_rank": {"type": "integer", "minimum": 1, "maximum": 20, "description": "First inventory seed rank, starting at 1. Requires input_path."},
        "fallback_thresholds": {
            "type": "object", "properties": thresholds, "required": list(LIMITS),
            "additionalProperties": False,
            "description": "Optional complete second set of floors, only when explicitly requested for an empty archive screen. Same population and top_k. Retention is a fraction.",
        },
        **thresholds,
    }
    prediction = {"input_path": dict(PATH, description="One .cif or the upstream design membrane_result.json.")}
    properties = {DESIGN: design, SURROGATE: {**prediction, **thresholds}, UNIMOF: prediction}
    for name, fields in properties.items():
        required = ["output_dir"] if name == DESIGN else ["output_dir", "input_path"]
        schema = {"type": "object", "properties": {**fields, "output_dir": PATH},
                  "required": required, "additionalProperties": False}
        yield name, {"description": descriptions[name] + " Slurm. Use a fresh output_dir. Output membrane_result.json. Check inspect_workflow_result after completion.",
                     "schema": schema}


def checkpoint_conditions(parameters):
    """A fixed checkpoint cannot answer an explicit incompatible target."""
    from .unit_contract import convert_physical_units
    unit = parameters.get("pressure_unit")
    values = parameters.get("pressure_range")
    if values and unit:
        system = {"pa": "Pa", "kpa": "kPa", "mpa": "MPa", "bar": "bar", "atm": "atm"}
        pressures = convert_physical_units(values, "pressure", system[unit.lower()], "bar")["value"]
        if any(abs(value - 1.0) > 1e-9 for value in pressures):
            return "该 Uni-MOF 权重仅适用于标称总压 1 bar，无法外推到所请求的压力。"
    return ""


def argument_issues(tool, arguments):
    if tool == DESIGN:
        if "fallback_thresholds" in arguments:
            import math
            fallback = arguments["fallback_thresholds"]
            if (any(arguments.get(k) for k in ("list_seeds", "edit", "rebuild", "input_path", "frank_wolfe"))
                    or not isinstance(fallback, dict) or set(fallback) != set(LIMITS)
                    or not all(type(v) in (float, int) and 0 < v < math.inf for v in fallback.values())):
                return ["fallback_thresholds requires an archive-only search and all three positive finite floors"]
        inventory = arguments.get("list_seeds")
        if arguments.get("seed") is not None and not str(arguments["seed"]).strip():
            return ["A nonempty exact seed name is required"]
        if "include_seed" in arguments and (inventory or not arguments.get("edit")):
            return ["include_seed applies to fresh edits only"]
        edit = arguments.get("edit")
        if inventory:
            if arguments.get("seed") or arguments.get("rebuild") or {"input_path", "seed_rank", "seed_count", *LIMITS} & arguments.keys():
                return ["Seed inventory accepts edit, top_k and frank_wolfe only"]
        elif arguments.get("frank_wolfe"):
            return ["Use frank_wolfe with list_seeds, then pass its inventory to an edit node"]
        elif edit:
            if bool(arguments.get("seed")) == bool(arguments.get("input_path")):
                return ["Choose exactly one seed or seed inventory input_path for an edit"]
            if arguments.get("rebuild") or set(LIMITS) & arguments.keys():
                return ["Edits include assembly. Apply screening thresholds on the downstream surrogate node"]
            if type(arguments.get("top_k")) is int and arguments["top_k"] > 4:
                return ["Use at most four fresh edits per node"]
        elif arguments.get("input_path"):
            return ["Seed inventory input_path requires edit"]
        if {"seed_rank", "seed_count"} & arguments.keys() and not arguments.get("input_path"):
            return ["seed_rank and seed_count require a seed inventory input_path"]
    elif tool == SURROGATE and set(LIMITS) & arguments.keys() and str(arguments.get("input_path")).lower().endswith(".cif"):
        return ["Retention screening requires fresh edit records and parent metrics"]
    return []


def installation(tool, arguments):
    from bimem_agent.paths import get_runtime_section

    adapter = ADAPTERS[tool]
    settings = get_runtime_section("membrane").get(adapter)
    if not isinstance(settings, dict):
        raise ValueError(f"Configure membrane.{adapter} in runtime.json")
    required = {
        DESIGN: ["archive_dir", "project_root"],
        SURROGATE: ["project_root", "campaign", "transport_python"],
        UNIMOF: ["root"],
    }[tool]
    if arguments.get("frank_wolfe"):
        required.append("fw_prefix")
    if "runtime_script" in settings:
        required.append("runtime_script")
    for key in ["python", *required]:
        path = Path(settings.get(key, ""))
        folder = key in {"project_root", "archive_dir", "root", "fw_prefix"}
        if not path.is_absolute() or not (path.is_dir() if folder else path.is_file()):
            raise ValueError(f"Missing absolute installation path membrane.{adapter}.{key}")
        if key.endswith("python") and not os.access(path, os.X_OK):
            raise ValueError(f"Interpreter is not executable: membrane.{adapter}.{key}")
    if settings.get("device", "cpu") != "cpu":
        raise ValueError("This membrane worker profile requires CPU inference")
    return settings


def lookup_seed(arguments):
    """Resolve recipe identifiers without running a solver or exposing archive paths."""
    from .raspa_assets import _read

    directory = Path(installation(DESIGN, {})["archive_dir"])
    prepared, manifest = _read(directory / "prepared.json")
    pins = json.loads(prepared)["config_sha256"]
    if not isinstance(pins, dict) or not 1 <= len(pins) <= 32:
        raise ValueError("Invalid seed catalog manifest")
    names = set()
    for shard, expected in pins.items():
        if shard in {".", ".."} or Path(shard).name != shard:
            raise ValueError("Invalid campaign shard")
        data, fact = _read(directory / shard / "campaign.json")
        if fact["sha256"] != expected:
            raise ValueError("Seed catalog differs from the prepared campaign")
        for row in json.loads(data)["rows"]:
            names.add(row["name"])
    seed = arguments["seed"]
    if not isinstance(seed, str) or not 1 <= len(seed) <= 256:
        raise ValueError("Expected a seed identifier of at most 256 characters")
    matches = [] if seed in names else get_close_matches(seed, sorted(names), n=5, cutoff=0.65)
    return dict(read_only=True, requested=seed, exact_match=seed in names, alternatives=matches,
                catalog_size=len(names), manifest_sha256=manifest["sha256"], substitution_authorized=False)


def _snapshot(root, source, config):
    from .ml_inputs import snapshot_source
    staged, fact = snapshot_source(root, source, config, kind="cif")
    return {"cif_path": str(staged), "cif_sha256": fact["sha256"], "source": fact["path"]}


def _inputs(tool, arguments, root, config):
    from .workspace import resolve_project_path

    request = {k: v for k, v in arguments.items() if k not in {"output_dir", "input_path"}}
    if "input_path" not in arguments:
        return request, [], None
    source = resolve_project_path(arguments["input_path"], config.project_root)
    if source.suffix.lower() == ".cif" and tool != DESIGN:
        return request, [_snapshot(root, source, config)], None
    if source.name != RESULT:
        raise ValueError("Use a CIF or the upstream membrane_result.json")
    data, fact = read_owned(root, source)
    payload = json.loads(data)
    if payload.get("tool") != DESIGN or payload.get("owner") != root_owner(root):
        raise ValueError("Expected a design receipt from this conversation")
    from .job_watch import get_watch
    check_job(get_watch().get(str(payload["job_id"])) or {}, payload, source.parent)
    from .parallel_workflow import WorkflowStore
    store = WorkflowStore(Path(config.project_root) / "data/state/parallel_workflows.json")
    workflow = store.snapshot(store.identity(root.parent.name, root.name))
    producers = [node for node in workflow.get("nodes", {}).values()
                 if node.get("attempt_id") == payload["attempt_id"]
                 and node.get("status") == "succeeded" and node.get("contract", {}).get("tool") == DESIGN
                 and node.get("node_verification")]
    if len(producers) != 1:
        raise ValueError("The design must be verified in the active workflow before reuse")
    dossier = producers[0].get("validation_dossier") or {}
    sources = dossier.get("method_facts", {}).get("membrane_native", {}).get("sources", [])
    if fact not in sources:
        raise ValueError("The design result changed after acceptance")
    design = payload["result"]
    if tool == DESIGN:
        rank = request.pop("seed_rank", 1)
        if design["mode"] != "seed_inventory" or rank > len(design["seeds"]):
            raise ValueError("Requested seed rank unavailable in this inventory")
        count = request.pop("seed_count", 1)
        selected = design["seeds"][rank - 1:rank - 1 + count]
        if len(selected) != count or count * request.get("top_k", 1 if count > 1 else 3) > 20:
            raise ValueError("Choose available seeds and at most 20 total edits")
        if any(request["edit"] not in item["edits"] for item in selected):
            raise ValueError("Edit is unavailable for the selected seed")
        if count == 1:
            request["seed"] = selected[0]["name"]
        else:
            request["seeds"] = [item["name"] for item in selected]
        return request, [], fact
    if design["mode"] not in {"archive_screen", "archive_rebuild", "linker_edit"}:
        raise ValueError("Build candidate structures before prediction")
    if set(LIMITS) & request.keys() and design["mode"] != "linker_edit":
        raise ValueError("Fresh retention thresholds require an edit result with parent metrics")
    inputs = []
    for row in design["candidates"]:
        path = Path(row["cif_path"])
        if not path.is_relative_to(source.parent):
            raise ValueError("CIF does not belong to the supplied design")
        item = _snapshot(root, path, config)
        if item["cif_sha256"] != row["cif_sha256"]:
            raise ValueError("Candidate CIF changed after assembly")
        item.update(name=row["name"], parent_name=row.get("root"))
        if tool == SURROGATE:
            receipt = Path(row["construction_path"])
            raw, proof = read_owned(root, receipt)
            if not receipt.is_relative_to(source.parent) or proof["sha256"] != row["construction_sha256"]:
                raise ValueError("Construction receipt changed after assembly")
            staged = root / "ml_inputs" / "construction" / (proof["sha256"] + ".json")
            immutable_bytes(root, staged, raw, reuse_identical=True)
            item.update(construction_path=str(staged), construction_sha256=proof["sha256"])
        inputs.append(item)
    if inputs:
        for reference in design.get("seed_references", []):
            path = Path(reference["cif_path"])
            if not path.is_relative_to(source.parent):
                raise ValueError("Reference CIF is outside the supplied design")
            item = _snapshot(root, path, config)
            if item["cif_sha256"] != reference["cif_sha256"]:
                raise ValueError("Parent CIF changed after assembly")
            item.update(name=reference["name"], role="seed")
            if tool == SURROGATE:
                request.setdefault("seed_references", []).append(item)
            else:
                inputs.append(item)
    if len(inputs) > (30 if tool == UNIMOF else 20) or len({r["cif_sha256"] for r in inputs}) != len(inputs):
        raise ValueError("Too many inputs or duplicate candidate structures")
    if tool == SURROGATE and design["mode"] == "linker_edit":
        request["design"] = design
    return request, inputs, fact


def check_job(job, payload, work):
    expected = {**payload["owner"], "tool": payload["tool"], "attempt_id": payload["attempt_id"],
                "job_id": payload["job_id"], "work_dir": str(work), "state": "COMPLETED",
                "terminal": True, "failed": False}
    if any(job.get(key) != value for key, value in expected.items()):
        raise ValueError("Expected the same owned, completed Slurm attempt")


def submit(tool, arguments):
    from .config import get_config
    from .slurm import submit_job
    from .workspace import session_root

    context = get_context()
    allocation = context.get("resource_allocation") or {}
    if (not all(context.get(key) for key in ("username", "conv_id", "attempt_id", "recovery_key", "recovery_path"))
            or context.get("tool_name") != tool or not allocation.get("resource_review_id")):
        raise ValueError("Requires an approved DAG node with resource review and recovery identity")
    config = get_config()
    root = session_root()
    root.mkdir(parents=True, exist_ok=True)
    work = Path(arguments["output_dir"])
    if not work.is_absolute():
        work = root / work
    if not work.is_relative_to(root) or work == root or work.resolve() != work:
        raise ValueError("Use a new non-linked output_dir within this conversation")
    settings = installation(tool, arguments)
    if tool == DESIGN and arguments.get("seed"):
        lookup = lookup_seed(arguments)
        if not lookup["exact_match"]:
            return dict(error="Seed is absent from the configured archive", error_kind="unknown_seed",
                        executed=False, submitted=False, lookup=lookup,
                        next_action="Report the exact miss. Confirm a changed seed before screening alternatives.")
    request, inputs, parent = _inputs(tool, arguments, root, config)
    adapter = ADAPTERS[tool]
    if allocation.get("nodelist") == "node06":
        raise ValueError("Excluded compute node")
    files = ["membrane_worker.py", f"membrane_{adapter}.py"]
    if tool == SURROGATE:
        files.append("membrane_inverse.py")
    sources = {name: hashlib.sha256((TOOLS_DIR / name).read_bytes()).hexdigest() for name in files}
    spec = dict(tool=tool, owner=root_owner(root), attempt_id=context["attempt_id"], config=settings,
                adapter=adapter, request=request, inputs=inputs, parent=parent, sources=sources,
                cpus=allocation["cpus"])
    if any(char in str(work) for char in ("\n", "\r", "%")):
        raise ValueError("Slurm output path cannot contain newline or expansion markers")
    if work.exists() and any(work.iterdir()):
        raise ValueError("Choose a fresh output directory for this attempt")
    frozen = immutable_bytes(root, work / "membrane_request.json",
                             json.dumps(spec, sort_keys=True, allow_nan=False).encode())
    command = shlex.join([settings["python"], "-B", str(TOOLS_DIR / files[0]), frozen["path"], frozen["sha256"]])
    if settings.get("runtime_script"):
        command = "source " + shlex.quote(settings["runtime_script"]) + "\n" + command
    response = submit_job(job_name="membrane_" + adapter, command=command, work_dir=str(work),
                          cpus_per_task=allocation["cpus"], memory_mb=allocation["memory_mb"],
                          nodelist=allocation["nodelist"], partition=allocation["partition"],
                          extra_directives=["--exclude=node06"], walltime="00:30:00",
                          env_exports={"PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1",
                                       "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    if response.get("submitted") and not str(response.get("job_id", "")).isdecimal():
        response.update(submitted=False, uncertain=True, reason="Reconcile missing Slurm job identity")
    return {**response, "work_dir": str(work), "request_sha256": frozen["sha256"],
            "expected_outputs": [str(work / RESULT)], "scientific_acceptance": False}
