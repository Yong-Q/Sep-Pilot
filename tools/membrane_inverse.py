"""COF archive screening and bounded PORMAKE assembly for the C2 pair."""
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys


DEFAULTS = dict(min_adsorption_ratio=1.25, min_diffusion_ratio=1.30, min_retention=0.80)


def _checked(path, expected):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Archive digest mismatch for {Path(path).name}")
    return data


def _save(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def _positive(value):
    if isinstance(value, bool) or not isinstance(value, (str, float, int)):
        raise ValueError("Expected a finite positive quantity")
    if not math.isfinite(float(value)) or float(value) <= 0:
        raise ValueError("Expected a finite positive quantity")
    return float(value)


def _metrics(row):
    q4, q6 = _positive(row["q4"]), _positive(row["q6"])
    d4, d6 = (_positive(10 ** float(row[key])) for key in ("logD4", "logD6"))
    return dict(q4=q4, q6=q6, D4_m2_s=d4, D6_m2_s=d6,
                adsorption_ratio=_positive(q4 / q6), diffusion_ratio=_positive(d4 / d6))


def _screen(rows, gate, thresholds, seed):
    roots = {r["name"]: _metrics(r) for r in rows if r["round"] == "0"}
    for row in rows:
        if row["round"] == "0" or (seed and seed != row["root"]):
            continue
        parent = roots[row["root"]]
        values = _metrics(row)
        stats = _evaluate(values, parent, gate, thresholds)
        if stats is None:
            continue
        item = {key: row[key] for key in
                ("name", "root", "parent", "operator", "cif_sha256", "cif_path")}
        yield dict(item, **stats, status="archived_prediction")


def _evaluate(values, parent, gate, thresholds, reasons=None):
    qa = values["adsorption_ratio"]
    da = values["diffusion_ratio"]
    q_fraction = values["q4"] / parent["q4"]
    d_fraction = values["D4_m2_s"] / parent["D4_m2_s"]
    checks = {
        "adsorption_ratio": qa >= max(thresholds["min_adsorption_ratio"], parent["adsorption_ratio"]),
        "diffusion_ratio": da >= max(thresholds["min_diffusion_ratio"], parent["diffusion_ratio"]),
        "q4_retention": q_fraction >= thresholds["min_retention"],
        "D4_retention": d_fraction >= thresholds["min_retention"],
        "q4_floor": values["q4"] >= gate["q4_min_molL"],
        "D4_floor": math.log10(values["D4_m2_s"]) >= gate["D4_log10_min_m2_s"],
    }
    if not all(checks.values()):
        if reasons is not None:
            reasons.extend(key for key, passed in checks.items() if not passed)
        return None
    loss = 2 * max(0, -math.log(q_fraction)) + max(0, -math.log(d_fraction))
    return dict(**values, q4_retention=q_fraction, D4_retention=d_fraction,
                capacity_loss=loss / 3)


def _limits(params):
    return {key: _positive(params.get(key, val)) for key, val in DEFAULTS.items()}


def _rank(item):
    return (item["capacity_loss"], -item["adsorption_ratio"], -item["diffusion_ratio"], item["name"])


def screen_fresh(design_result: dict, rows: list, thresholds: dict, *, seed_rows=None) -> dict:
    """Join by exact CIF content and evaluate freshly scored edits against their own root."""
    if design_result["mode"] != "linker_edit":
        raise ValueError("Expected fresh linker edits")
    candidates = design_result["candidates"]
    expected = {item["cif_sha256"]: item for item in candidates}
    received = {row["cif_sha256"] for row in rows}
    if len(expected) != len(candidates) or len(received) != len(rows) or expected.keys() != received:
        raise ValueError("Predictions must cover each candidate CIF exactly once")
    limits = _limits(thresholds)
    rescored = {}
    if seed_rows is not None:
        references = {item["name"]: item["cif_sha256"] for item in design_result["seed_references"]}
        if len(seed_rows) != len(references) or {item["name"]: item["cif_sha256"] for item in seed_rows} != references:
            raise ValueError("Seed predictions do not match their original structures")
        rescored = {item["name"]: item for item in seed_rows}
    selected = []
    unscorable = 0
    rejected = []
    for row in rows:
        if row["status"] != "scored":
            rejected.append(dict(cif_sha256=row["cif_sha256"], reasons=[row.get("reason", "unscorable")]))
            unscorable += 1
            continue
        log4, log6 = row["predicted_logD"]
        values = _metrics(dict(q4=row["q4"], q6=row["q6"], logD4=log4, logD6=log6))
        reasons = []
        candidate = expected[row["cif_sha256"]]
        if "seed_metrics_by_name" in design_result:
            parent = design_result["seed_metrics_by_name"][candidate["root"]]
            gate = design_result["common_gate_by_name"][candidate["root"]]
        else:
            parent, gate = design_result["seed_metrics"], design_result["common_gate"]
        if seed_rows is not None:
            parent = rescored[candidate["root"]]
            if parent["status"] != "scored":
                rejected.append(dict(cif_sha256=row["cif_sha256"], reasons=["parent_unscorable"]))
                unscorable += 1
                continue
        row["min_effective_adsorption_ratio"] = max(limits["min_adsorption_ratio"], parent["adsorption_ratio"])
        row["min_effective_diffusion_ratio"] = max(limits["min_diffusion_ratio"], parent["diffusion_ratio"])
        row["q4_retention"] = values["q4"] / parent["q4"]
        row["D4_retention"] = values["D4_m2_s"] / parent["D4_m2_s"]
        stats = _evaluate(values, parent, gate, limits, reasons)
        if stats:
            selected.append(dict(candidate, **stats, status="scored"))
        else:
            rejected.append(dict(cif_sha256=row["cif_sha256"], reasons=reasons))
    selected.sort(key=_rank)
    reviews = {c["name"]: c["archived_native_review"] for c in candidates if "archived_native_review" in c}
    return dict(rejected=rejected, qualified=len(selected), candidates=selected, native_reviews=reviews,
                reference_basis='same_batch' if seed_rows is not None else 'archived_parent',
                qualified_names=[item["name"] for item in selected], thresholds=limits,
                scanned=len(rows), unscorable=unscorable, physical_validation=False)


# Two attachment points leave axial rotation unconstrained. A full SVD fit
# selects an arbitrary twist from roundoff and can change the packing.
_ASSEMBLY_PROFILE = {
    "orientation": "two_port_shortest_arc_v1",
    "rng_seed": 42,
    "physical_validation": False,
}


def _two_port_orientation(target, source):
    """Align the ordered source axis to target by a proper shortest rotation.

    PORMAKE passes centred, normalised local axes and expects a row-vector
    rotation. Its subsequent clash screen and axial repair still run.
    """
    import numpy as np

    def unit(points):
        delta = points[1] - points[0]
        length = np.linalg.norm(delta)
        if not math.isfinite(length) or length <= 1e-12:
            raise ValueError("Two finite, distinct connection points required")
        return delta / length

    a, b = unit(source), unit(target)
    cross = np.cross(a, b)
    sine = np.linalg.norm(cross)
    cosine = float(np.clip(a @ b, -1, 1))
    if sine <= 1e-12:
        rotation = np.eye(3)
        if cosine < 0:
            # For opposite axes fix the 180-degree rotation by the least
            # aligned basis vector. Tie-break only the choice of basis.
            basis = np.eye(3)[np.argmin(np.round(abs(a), 11))]
            normal = np.cross(a, basis)
            normal /= np.linalg.norm(normal)
            rotation = 2 * np.outer(normal, normal) - rotation
    else:
        x, y, z = cross / sine
        skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
        rotation = (np.eye(3) + sine * skew + (1 - cosine) * (skew @ skew)).T
    return rotation, np.linalg.norm(target - source @ rotation) / math.sqrt(2)


def _assembly_worker(binding_path):
    """Run only in the disposable assembly process, never in the API."""
    import random
    import numpy as np

    random.seed(_ASSEMBLY_PROFILE["rng_seed"])
    np.random.seed(_ASSEMBLY_PROFILE["rng_seed"])
    import pormake.locator as locator
    from inverse_design.dreaming_pipeline.computed_proposals import _build_worker

    native = locator.find_best_orientation

    def orient(p, q):
        if p.shape == q.shape == (2, 3):
            return _two_port_orientation(p, q)
        return native(p, q)

    locator.find_best_orientation = orient
    try:
        _build_worker(binding_path)
    finally:
        locator.find_best_orientation = native


def _build(project, folder, binding):
    runtime = folder / "runtime"
    runtime.mkdir()
    result = folder / "construction.json"
    binding.update(runtime=str(runtime), result=str(result),
                   candidates=str(folder / "candidates"))
    path = folder / "binding.json"
    profile = dict(_ASSEMBLY_PROFILE)
    env = dict(os.environ, PYTHONPATH=str(project), OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONHASHSEED=str(profile["rng_seed"]))
    # Keep the same reduction kernels on the site's heterogeneous x86 CPUs.
    # All numerical environment controls are scoped to the isolated worker.
    if os.uname().machine == "x86_64":
        env.update(OPENBLAS_CORETYPE="Nehalem", MKL_CBWR="COMPATIBLE",
                   NPY_DISABLE_CPU_FEATURES="AVX2,FMA3,AVX512F,AVX512_SKX")
        profile["openblas_coretype"] = env["OPENBLAS_CORETYPE"]
    binding["assembly_profile"] = profile
    _save(path, binding)
    with (folder / "assembly.log").open("x") as log:
        subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()),
                        "--assemble", str(path)],
                       env=env, cwd=runtime, stdout=log, stderr=subprocess.STDOUT,
                       timeout=600, check=True)
    receipt = json.loads(result.read_text())
    expected = {r["name"]: r for r in binding["requests"]}
    names = [r["name"] for r in receipt["records"] + receipt["failures"]]
    if sorted(names) != sorted(expected):
        raise ValueError("Incomplete PORMAKE construction receipt")
    for row in receipt["records"]:
        spec = expected[row["name"]]
        if (row["status"] != "construction_pass" or row["source_seed"] != spec["seed_name"]
                or row["components"] != spec["components"]
                or row["canonical_key"] != spec["score_metadata"]["generation"]["canonical_key"]):
            raise ValueError("PORMAKE changed the requested linker or seed")
        Path(row["cif_path"]).resolve().relative_to(folder)
        _checked(row["cif_path"], row["cif_sha256"])
    return receipt


def _parents(campaign):
    baseline = campaign["read_only_baseline"]
    seeds = json.loads(_checked(baseline, campaign["source_pins"][baseline]))["scored"]
    recipe = campaign["recipe"]
    elements = json.loads(_checked(recipe["path"], recipe["sha256"]))["framework"]
    return seeds, set(elements)


def _methyl_edits(smiles, elements):
    """Replace three F on the same terminal carbon while preserving attachment sites."""
    from rdkit import Chem
    from inverse_design.population_design.graph_edits import _checked_smiles

    molecule = Chem.MolFromSmiles(smiles)
    pattern = Chem.MolFromSmarts("[C;X4;!$([C]-[Fr])]([F])([F])[F]")
    products = set()
    for carbon, *fluorines in molecule.GetSubstructMatches(pattern):
        edited = Chem.RWMol(molecule)
        edited.GetAtomWithIdx(carbon).SetNoImplicit(False)
        for index in sorted(fluorines, reverse=True):
            edited.RemoveAtom(index)
        products.add(_checked_smiles(edited.GetMol(), elements, max_atoms=256))
    return sorted(products)


def _proposals(graph, parent, elements, edit):
    if edit != "CF3_to_CH3":
        if edit not in graph.mutations.OPERATORS:
            raise ValueError("Unsupported graph edit")
        return [p for p in graph.neighbors(parent, elements) if p["operator"] == edit]
    proposals = []
    for smiles in _methyl_edits(parent["smiles"], elements):
        try:
            components = graph.mutations._encode(smiles)
        except (ValueError, RuntimeError, IndexError, KeyError, AssertionError):
            continue
        proposals.append(dict(components=components, canonical_key=json.dumps([smiles])))
    return proposals


def _inventory(project, campaign, edit, limit):
    sys.path.insert(0, str(project))
    try:
        from inverse_design.population_design import material_evolution as mutations

        if edit and edit not in (*mutations.OPERATORS, "CF3_to_CH3"):
            raise ValueError("Unsupported graph edit")
        seeds, elements = _parents(campaign)
        inventory = []
        for parent in seeds:
            proposals = mutations.enumerate_mutations(parent["smiles"], elements)["candidates"]
            edits = {p["operator"] for p in proposals}
            if _methyl_edits(parent["smiles"], elements):
                edits.add("CF3_to_CH3")
            if not edits or (edit and edit not in edits):
                continue
            inventory.append(dict(name=parent["name"], source_seed=parent["source_seed"],
                                  linker_smiles=parent["smiles"], edits=sorted(edits)))
            if len(inventory) == limit:
                break
        return inventory
    finally:
        sys.path.pop(0)


def _frank_wolfe(project, prefix, inventory, floor, count):
    """Optimize on the restricted hull of editable, named archived recipes."""
    sys.path.insert(0, str(project))
    try:
        import numpy as np
        import torch
        from inverse_design.dreaming_v5.physical import load_field
        from inverse_design.dreaming_v5.pretrained import TrainScaling
        from inverse_design.dreaming_v5.recipe_optimizer import continuous_proposals
        from inverse_design.dreaming_v5.recipe_space import compile_space

        torch.set_num_threads(1)
        receipt = json.loads((prefix / "completed.json").read_text())
        manifest = json.loads(_checked(prefix / "seeds.json", receipt["seed_manifest_sha256"]))
        pins = manifest["source_pins"]

        def asset(filename):
            path, = [key for key in pins if Path(key).name == filename]
            return _checked(path, pins[path])

        with np.load(io.BytesIO(asset("descriptors.npz")), allow_pickle=False) as data:
            names, features = data["names"].tolist(), data["X"]
        with np.load(io.BytesIO(asset("tokens.npz")), allow_pickle=False) as data:
            if data["names"].tolist() != names:
                raise ValueError("Token and descriptor inventory order differs")
        by_name = {r["name"]: r for r in inventory if r["name"] == r["source_seed"]}
        eligible = [i for i, name in enumerate(names) if name in by_name]
        summary = dict(eligible=len(eligible), inventory=len(names), steps=0)
        if not eligible:
            return [], summary
        metadata = json.loads(asset("metadata.json"))
        scaling = TrainScaling.fit(features[metadata["folds"]["0"]["train"]])
        models = json.loads(asset("fit_complete.json"))["models"]
        fields = []
        for gas in ("C2H4", "C2H6"):
            model = models[gas]
            path = model["path"]
            if model["sha256"] != pins[path]:
                raise ValueError("Field training receipt mismatch")
            _checked(path, pins[path])
            fields.append(load_field(path, "D_" + gas))

        def acquisition(z):
            d4, d6 = (field(z) for field in fields)
            return d4 - d6 - 2 * torch.relu(floor - d4)

        space = compile_space(names, features, json.loads(asset("catalog.json")))
        anchors = np.random.default_rng(20261203).choice(
            eligible, size=min(count, len(eligible)), replace=False).tolist()
        result = continuous_proposals(acquisition, space, features, scaling.mean, scaling.scale,
                                      anchors, eligible, steps=64)
        selected = [dict(by_name[names[r["index"]]], acquisition=float(r["hard_acquisition"]),
                         fallback=r.get("fallback")) for r in result["selected"]]
        summary.update(steps=result["steps"], optimizer=result["optimizer"],
                       field_sha256={g: models[g]["sha256"] for g in ("C2H4", "C2H6")})
        return selected, summary
    finally:
        sys.path.pop(0)


def _seed_reference(parent, folder, include):
    name = parent["name"]
    try:
        data = _checked(parent["cif_path"], parent["cif_sha256"])
    except (KeyError, OSError, ValueError) as error:
        raise ValueError(f"Missing or changed seed CIF for {name}") from error
    if not include:
        return []
    directory = folder / "reference"
    directory.mkdir()
    path = directory / "seed.cif"
    with path.open("xb") as stream:
        stream.write(data)
    return [dict(name=name, cif_path=str(path), cif_sha256=parent["cif_sha256"])]


def _edit(project, folder, campaign, request, count):
    # Lazy imports keep archive screening usable with just the standard library.
    sys.path.insert(0, str(project))
    try:
        from inverse_design.cg_pareto64 import resolve_sources
        from inverse_design.population_design import hard_graph_campaign as graph

        edit = request["edit"]
        pins = campaign["source_pins"]
        seeds, elements = _parents(campaign)
        parent, = [r for r in seeds if r["name"] == request["seed"]]
        references = _seed_reference(parent, folder, request.get("include_seed", True))
        proposals = _proposals(graph, parent, elements, edit)
        if not proposals:
            return dict(candidates=[], reason="no_encodable_edit", attempted=0, seed_references=references)
        _, requests = graph.build_requests(parent, proposals[:count], round_index=1, pins={})
        catalog = campaign["catalog"]
        sources = json.loads(_checked(catalog, pins[catalog]))
        registry = folder / "registry"
        local_pins = {}
        for source in resolve_sources(parent["source_seed"], sources, {}):
            suffix = ".cgd" if source["role"] == "topologies" else ".xyz"
            dst = registry / source["role"] / (source["name"] + suffix)
            dst.parent.mkdir(parents=True, exist_ok=True)
            digest = source["source"]["sha256"]
            dst.write_bytes(_checked(source["copy_from"], digest))
            local_pins[str(dst)] = digest
    finally:
        sys.path.pop(0)
    receipt = _build(project, folder, dict(registry=str(registry), requests=requests,
                                           source_pins=local_pins))
    candidates = [dict(name=r["name"], root=parent["name"], operator=edit,
                       cif_path=r["cif_path"], cif_sha256=r["cif_sha256"],
                       assembly_profile=dict(_ASSEMBLY_PROFILE),
                       structure_id=r["name"] + "@" + r["cif_sha256"],
                       construction_path=str(folder / "construction.json"),
                       linker_smiles=r["canonical_linker_smiles"], status="unscored")
                  for r in receipt["records"]]
    failures = [dict(name=row["name"], status=row["status"], reason=row.get("error"))
                for row in receipt["failures"]]
    return dict(candidates=candidates, attempted=len(requests), rejected=len(failures),
                failures=failures, seed_references=references, construction_path=str(folder / "construction.json"))


def _export(item, archive, folder, project):
    source = Path(item["cif_path"]).resolve()
    source.relative_to(archive)
    data = _checked(source, item["cif_sha256"])
    build = source.parents[2]
    folder.mkdir()
    if project:
        binding = json.loads((build / "binding.json").read_text())
        binding["requests"] = [r for r in binding["requests"] if r["name"] == item["name"]]
        if len(binding["requests"]) != 1:
            raise ValueError("Ambiguous construction request")
        receipt = _build(project, folder, binding)
        if receipt["failures"]:
            raise ValueError(f"PORMAKE rebuild failed for {item['name']}")
        row, = receipt["records"]
        if row["cif_sha256"] != item["cif_sha256"]:
            raise ValueError("Rebuilt CIF differs from scored CIF. Fresh inference is required.")
        item["cif_path"] = row["cif_path"]
    else:
        original = (build / "construction.json").read_bytes()
        receipt = json.loads(original)
        row, = [r for r in receipt["records"] if r["name"] == item["name"]]
        if row["status"] != "construction_pass" or row["cif_sha256"] != item["cif_sha256"]:
            raise ValueError("Construction and score evidence disagree")
        target = folder / source.name
        target.write_bytes(data)
        item["cif_path"] = str(target)
        keys = ("name", "cif_sha256", "source_seed", "status", "canonical_key",
                "canonical_linker_smiles", "components")
        record = {key: row[key] for key in keys}
        record["cif_path"] = str(target)
        excerpt = dict(records=[record], source_sha256=hashlib.sha256(original).hexdigest())
        _save(folder / "construction.json", excerpt)
    item["construction_path"] = str(folder / "construction.json")
    item["linker_smiles"] = row["canonical_linker_smiles"]


def _attach_native_review(archive, candidates):
    """Carry archived physical caveats only for identical scored structures."""
    review = archive / "verification/result.json"
    manifest = archive / "verification/prepared/selected.json"
    if not candidates or not review.exists() or not manifest.exists():
        return
    identities = {(item["name"], item["cif_sha256"]) for item in json.loads(manifest.read_text())}
    content = review.read_bytes()
    evidence = json.loads(content)
    for candidate in candidates:
        name = candidate["name"]
        if (name, candidate["cif_sha256"]) not in identities:
            continue
        quality = evidence["quality"][name]
        warnings = {warning for paths in quality["directions"].values() for path in paths
                    for warning in (path.get("warnings") or "").split(";") if warning}
        candidate["archived_native_review"] = dict(
            quality=quality["quality"], warnings=sorted(warnings),
            pair_diffusion_gate=evidence["accepted_native_diffusion_gate"],
            pair_joint_validated=evidence["actual_joint_validated"],
            result_sha256=hashlib.sha256(content).hexdigest())


def _batch_edit(project, out, assignments, request, count):
    candidates, failures, seeds, gates = [], [], {}, {}
    references = []
    seen = set()
    attempted = 0
    for index, name in enumerate(request["seeds"]):
        campaign, metrics = assignments[name]
        seeds[name] = metrics
        gates[name] = campaign["common_gate"]
        folder = out / f"seed_{index:03d}"
        folder.mkdir()
        edit_request = dict(seed=name, edit=request["edit"], include_seed=request.get("include_seed", True))
        result = _edit(project, folder, campaign, edit_request, count)
        references.extend(result["seed_references"])
        attempted += result["attempted"]
        if result.get("reason"):
            failures.append(dict(root=name, status="proposal_failure", reason=result["reason"]))
        for failure in result.get("failures", []):
            failures.append(dict(failure, root=name, construction_path=result["construction_path"]))
        for item in result["candidates"]:
            if item["cif_sha256"] in seen:
                failures.append(dict(root=name, name=item["name"], status="duplicate",
                                     reason="same_cif_in_batch", cif_sha256=item["cif_sha256"]))
                continue
            seen.add(item["cif_sha256"])
            candidates.append(item)
    return dict(mode="linker_edit", seed_metrics_by_name=seeds, common_gate_by_name=gates,
                seed_count=len(seeds), attempted=attempted, candidates=candidates, failures=failures,
                seed_references=references,
                rejected=len(failures))


def _validate(request):
    seed = request.get("seed")
    edit = request.get("edit")
    for key in ("seed", "edit"):
        if key in request and (not isinstance(request[key], str) or not request[key].strip()):
            raise ValueError(f"{key} must be a nonempty string")
    if "fallback_thresholds" in request:
        alt = request["fallback_thresholds"]
        if (not isinstance(alt, dict) or set(alt) != set(DEFAULTS)
                or any(type(v) not in (int, float) for v in alt.values())
                or any(request.get(k) for k in ("edit", "list_seeds", "rebuild", "seeds", "input_path", "frank_wolfe"))):
            raise ValueError("A fallback requires three explicit thresholds and an archive-only screen")
        _limits(alt)
    inventory = request.get("list_seeds", False)
    if type(inventory) is not bool or (inventory and (seed or request.get("rebuild")
                                                    or DEFAULTS.keys() & request.keys())):
        raise ValueError("Seed inventory accepts only edit, frank_wolfe and top_k")
    fw = request.get("frank_wolfe", False)
    if type(fw) is not bool or (fw and not inventory):
        raise ValueError("frank_wolfe requires list_seeds")
    if "include_seed" in request and (type(request["include_seed"]) is not bool or inventory or not edit):
        raise ValueError("include_seed must be boolean and requires a linker edit")
    batch = "seeds" in request
    count = request.get("top_k", 1 if batch else 3)
    rebuild = request.get("rebuild", False)
    if type(count) is not int or not 1 <= count <= (4 if edit and not inventory else 20):
        raise ValueError("top_k must be 1..4 for edits or 1..20 for archive screening")
    if not isinstance(rebuild, bool) or (edit and rebuild):
        raise ValueError("rebuild is a boolean for archived designs only")
    if batch:
        names = request["seeds"]
        if (not edit or inventory or seed or not isinstance(names, list) or not 1 <= len(names) <= 10
                or any(not isinstance(name, str) or not name.strip() for name in names)
                or len(set(names)) != len(names) or count * len(names) > 20):
            raise ValueError("Batch edits require 1..10 distinct seeds and at most 20 total attempts")
    if edit and not inventory and (not (seed or batch) or DEFAULTS.keys() & request.keys()):
        raise ValueError("New edits require a seed. Apply thresholds after surrogate inference.")
    return seed, edit, inventory, fw, count, rebuild


def run(config: dict, request: dict, output_dir: Path) -> dict:
    seed, edit, inventory, fw, count, rebuild = _validate(request)
    archive = Path(config["archive_dir"]).resolve(strict=True)
    prepared = json.loads((archive / "prepared.json").read_text())
    thresholds = _limits(request)
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    project = Path(config["project_root"]).resolve(strict=True) if rebuild or edit or inventory else None
    summary = dict(uptake_unit="mol/L", diffusivity_unit="m²/s", gases=["C2H4", "C2H6"],
                   physical_validation=False, mixture_claim=False, matched_diffusion_condition_claim=False,
                   seed_selection="archived", archived_fw_sha256=prepared["actual_FW_sha256"])
    seeds = []
    matches = []
    # Hold only the already checked, in-memory snapshot until every shard was
    # evaluated. Reopening files here would allow the two rounds to diverge.
    fallback_inputs = []
    properties_sha256 = {}
    scanned = 0
    found = False
    floors = set()
    batch = request.get("seeds")
    assignments = {}
    campaigns = {}
    for shard, digest in prepared["config_sha256"].items():
        base = archive / shard
        campaign = json.loads(_checked(base / "campaign.json", digest))
        if inventory:
            floors.add(campaign["common_gate"]["D4_log10_min_m2_s"])
            seeds.extend(_inventory(project, campaign, edit, None if fw else count - len(seeds)))
            if not fw and len(seeds) == count:
                break
            continue
        names = {r["name"] for r in campaign["rows"]}
        if (seed and seed not in names) or (batch and names.isdisjoint(batch)):
            continue
        found = True
        completed = json.loads((base / "completed.json").read_text())
        table = _checked(base / "artifacts/properties.csv", completed["properties_sha256"])
        properties_sha256[shard] = completed["properties_sha256"]
        rows = list(csv.DictReader(io.StringIO(table.decode())))
        if batch:
            campaigns[shard] = digest
            for row in rows:
                if row["round"] == "0" and row["name"] in batch:
                    if row["name"] in assignments:
                        raise ValueError("Ambiguous archived seed")
                    assignments[row["name"]] = campaign, _metrics(row)
            continue
        if edit:
            root, = [row for row in rows if row["round"] == "0" and row["name"] == seed]
            summary.update(seed_metrics=_metrics(root), properties_sha256=properties_sha256,
                           campaign_sha256=digest, common_gate=campaign["common_gate"])
            result = _edit(project, out, campaign, request, count)
            _attach_native_review(archive, result["candidates"])
            return dict(summary, mode="linker_edit", **result)
        scanned += sum(r["round"] != "0" and (not seed or seed == r["root"]) for r in rows)
        matches.extend(_screen(rows, campaign["common_gate"], thresholds, seed))
        if "fallback_thresholds" in request and not matches:
            fallback_inputs.append((rows, campaign["common_gate"]))
    if batch:
        if set(batch) != assignments.keys():
            raise ValueError("No matching archived seed for one or more batch members")
        result = _batch_edit(project, out, assignments, request, count)
        _attach_native_review(archive, result["candidates"])
        return dict(summary, properties_sha256=properties_sha256, campaign_sha256_by_shard=campaigns,
                    **result)
    if inventory:
        if fw:
            if not config.get("fw_prefix"):
                raise ValueError("Frank–Wolfe requires the site fw_prefix directory")
            floor, = floors
            seeds, details = _frank_wolfe(project, Path(config["fw_prefix"]), seeds, floor, count)
            summary.update(seed_selection="frank_wolfe", frank_wolfe=details)
        return dict(summary, mode="seed_inventory", seeds=seeds, candidates=[])
    if not found:
        raise ValueError("No matching archived seed. Use list_seeds to obtain a valid name.")
    if "fallback_thresholds" in request:
        rounds = [dict(thresholds=thresholds, scanned=scanned, qualified=len(matches))]
        if not matches:
            thresholds = _limits(request["fallback_thresholds"])
            for rows, gate in fallback_inputs:
                matches.extend(_screen(rows, gate, thresholds, seed))
            rounds.append(dict(thresholds=thresholds, scanned=scanned, qualified=len(matches)))
        summary.update(screening_rounds=rounds, fallback_used=len(rounds) == 2)
    matches.sort(key=_rank)
    selected = matches[:count]
    _attach_native_review(archive, selected)
    for index, candidate in enumerate(selected):
        _export(candidate, archive, out / f"candidate_{index:03d}", project)
    return dict(summary, mode="archive_rebuild" if rebuild else "archive_screen",
                properties_sha256=properties_sha256, thresholds=thresholds, scanned=scanned,
                qualified=len(matches), candidates=selected)

if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--assemble":
        raise SystemExit("Expected --assemble and an isolated build binding")
    _assembly_worker(Path(sys.argv[2]))
