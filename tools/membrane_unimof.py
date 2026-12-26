"""Inference adapter for the paired C2 active-learning Uni-MOF checkpoint."""

import hashlib
import json
import math
import sys
from pathlib import Path
from unittest.mock import patch

GASES = ("C2H4", "C2H6")
CAMPAIGN = "c2_original_active_20261019"
BUDGET = "40712"
CHECKPOINT_SHA256 = "8791b57600fa040ba7a88fc76ce7800f35afce7868baf6c26f617b08d6716bf8"
DICTIONARY_SHA256 = "d3f655e15859dc44a4cdc71ffa8ddd1a1f55d80dc801fa1ad8d65403ba1ec2d4"
MANIFEST_SHA256 = "6e7e5193a2afd3d9a8f48dd922c35d1c9cdb4094c798f0ed9735803401b8ccbc"


def _paths(request):
    paths = request.get("cif_paths")
    if not isinstance(paths, list) or not paths:
        raise ValueError("cif_paths must be a nonempty list of absolute CIF paths")
    result = []
    for value in paths:
        path = Path(value)
        if not path.is_absolute() or path.suffix.lower() != ".cif" or not path.is_file():
            raise ValueError(f"Expected an existing absolute CIF path: {path}")
        result.append(path.resolve())
    if len(set(result)) != len(result):
        raise ValueError("Duplicate CIF paths")
    return result


def _records(paths, dictionary, args):
    import numpy as np
    from pymatgen.core import Structure
    from c2_transfer import make_record

    vocabulary = set(dictionary.read_text().splitlines())
    for index, path in enumerate(paths):
        structure = Structure.from_file(str(path), primitive=False)
        if not structure.is_ordered:
            raise ValueError(f"Resolve partial occupancies before inference: {path.name}")
        atoms = [species.symbol for species in structure.species]
        unknown = set(atoms) - vocabulary
        if unknown:
            raise ValueError(f"Atoms outside the Uni-MOF vocabulary: {sorted(unknown)}")
        count = len(atoms) - atoms.count("H") if args.remove_hydrogen else len(atoms)
        if not count or (args.max_atoms and count > args.max_atoms):
            raise ValueError(f"{path.name}: {count} atoms outside model range 1..{args.max_atoms}")
        coords = np.asarray(structure.cart_coords, dtype=np.float32)
        if not np.isfinite(coords).all():
            raise ValueError(f"Invalid atomic positions: {path.name}")

        for gas in GASES:
            yield make_record(dict(atoms=atoms, coordinates=coords), str(index), gas, 0.)


def _predict(data, model_root, checkpoint, paths, device):
    import torch
    from unicore import checkpoint_utils, tasks, utils

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Uni-MOF requested CUDA but no CUDA device is available")
    state = checkpoint_utils.load_checkpoint_to_cpu(str(checkpoint))
    args = state["args"]
    if (args.task_name != "CoRE_MAP" or args.arch != "unimof_v2_nogas_physics"
            or args.physics_mode != "real" or args.physics_feature_dim != 39):
        raise ValueError("Incompatible Uni-MOF C2 architecture")
    args.data = str(data)
    args.user_dir = str(model_root / "unimof")
    args.init_from_model = args.finetune_mol_model = None
    args.fp16 = False
    args.cpu = device == "cpu"
    args.distributed_world_size = 1
    args.distributed_no_spawn = True
    args.distributed_rank = 0
    args.num_workers = 0
    utils.import_user_module(args)
    from unimof.losses.regloss import Normalization, normalization_for_task

    normalizer = Normalization(*normalization_for_task(args))
    task = tasks.setup_task(args)
    model = task.build_model(args)
    model.load_state_dict(state["model"], strict=True)
    del state
    model.to(device).eval()
    # Uni-MOF's dataset wrapper keeps LMDB open in a global LRU. Feed the
    # same native transforms in memory to avoid stale NFS file handles.
    records = list(_records(paths, data / "dict.txt", args))
    with patch("unimof.tasks.unimof_v2.LMDBDataset", lambda _: records):
        task.load_dataset("predict", epoch=1)
    dataset = task.dataset("predict")
    dataset.set_epoch(1)
    values = {}
    with torch.no_grad():
        for start in range(0, len(dataset), 2):
            batch = dataset.collater([dataset[start], dataset[start + 1]])
            inputs = {key: value.to(device) for key, value in batch["net_input"].items()}
            logits = model(**inputs)[0].reshape(2)
            predictions = normalizer.inverse_transform(logits).cpu().tolist()
            for name, gas, value in zip(batch["material_id"], batch["task_name"], predictions):
                key = (int(name), gas)
                if key in values or not math.isfinite(value):
                    raise ValueError(f"Duplicate or invalid prediction for {key}")
                values[key] = value
    return values


def _pair(path, ethylene, ethane):
    valid = ethylene > 0 and ethane > 0
    row = dict(cif_path=str(path), q_C2H4=ethylene, q_C2H6=ethane,
               adsorption_ratio=ethylene / ethane if valid else None)
    if not valid:
        row["rejection_reason"] = "nonpositive_predicted_uptake"
    return row


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(config: dict, request: dict, output_dir: Path) -> dict:
    """Run once in a dedicated Uni-Core Python process with a trusted model root."""
    paths = _paths(request)
    device = config.get("device", "cpu")
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    model_root = Path(config["root"]) / "NEW_Molecule"
    if not model_root.is_absolute():
        raise ValueError("Uni-MOF root must be absolute")
    campaign = model_root / CAMPAIGN
    checkpoint = campaign / "runs" / BUDGET / "checkpoint_best.pt"
    source = campaign / "data" / BUDGET
    for path, expected in ((checkpoint, CHECKPOINT_SHA256),
                           (source / "dict.txt", DICTIONARY_SHA256),
                           (source / "manifest.json", MANIFEST_SHA256)):
        if _sha256(path) != expected:
            raise ValueError(f"Uni-MOF model bundle mismatch: {path.name}")
    manifest = json.loads((source / "manifest.json").read_text())
    if (manifest["task"] != "original_physical_C2_mixture_AL"
            or manifest["budget_materials"] != int(BUDGET)
            or manifest["physics_feature_dim"] != 39 or manifest["loading_unit"] != "mol/L"):
        raise ValueError("Incompatible Uni-MOF training manifest")
    input_digests = [_sha256(path) for path in paths]
    sys.path.insert(0, str(model_root))
    try:
        values = _predict(source, model_root, checkpoint, paths, device)
    finally:
        sys.path.remove(str(model_root))
    predictions = []
    for i, path in enumerate(paths):
        if _sha256(path) != input_digests[i]:
            raise ValueError(f"CIF changed during inference: {path.name}")
        row = _pair(path, values[i, "C2H4"], values[i, "C2H6"])
        row["cif_sha256"] = input_digests[i]
        predictions.append(row)
    return dict(
        model=f"Uni-MOF/{CAMPAIGN}/{BUDGET}", checkpoint_sha256=CHECKPOINT_SHA256,
        training_materials=int(BUDGET), label_source=manifest["label_source"],
        conditions=dict(temperature_K=298, nominal_total_pressure_bar=1,
                        mole_fractions=dict(C2H4=0.5, C2H6=0.5)),
        units=dict(q_C2H4="mol/L", q_C2H6="mol/L", adsorption_ratio="dimensionless"),
        predictions=predictions,
    )
