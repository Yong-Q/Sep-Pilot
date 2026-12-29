"""Bounded, offline replay of delivered CLI source on the original audited inputs."""

import ast
import hashlib
import os
from pathlib import Path
import re
import uuid


def _arguments(code):
    names = []
    shapes = {}
    for call in ast.walk(ast.parse(code)):
        if (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == "add_argument"
            and call.args
            and isinstance(call.args[0], ast.Constant)
        ):
            name = call.args[0].value
            if not isinstance(name, str) or not re.fullmatch(
                r"(?:--?)?[a-zA-Z][a-zA-Z0-9_-]{0,39}", name
            ):
                raise ValueError("unsupported CLI argument")
            names.append((call.lineno, name))
            if name in shapes:
                raise ValueError("ambiguous CLI argument")
            shape = {}
            for kw in call.keywords:
                if kw.arg in ("nargs", "action", "metavar"):
                    # Inspect literal declarations only. Never invoke callbacks or evaluate code.
                    if isinstance(kw.value, ast.Constant):
                        shape[kw.arg] = kw.value.value
                    elif isinstance(kw.value, ast.Tuple) and all(
                        isinstance(v, ast.Constant) and isinstance(v.value, str) for v in kw.value.elts
                    ):
                        shape[kw.arg] = tuple(v.value for v in kw.value.elts)
            shapes[name] = shape
    return [name for _, name in sorted(names)], shapes


def _argv(code, node, source, workflow):
    """Map common path-only CLIs. Never interpret caller-provided shell commands."""
    flags, shapes = _arguments(code)
    items = source["input_sources"]
    if not 1 <= len(items) <= 16:
        raise ValueError("unsupported input count")
    (csv,) = [item for item in items if item["path"].lower().endswith(".csv")]
    paths = [dict(path=csv["path"], input_id="source", format="csv", expected_sha256=csv["sha256"])]
    argv = ["analysis.py"]
    positional = [name for name in flags if not name.startswith("-")]
    if positional and len(positional) != 2:
        raise ValueError("ambiguous positional CLI inputs")
    if not flags:
        raise ValueError("no supported CLI")
    bound = {}
    for i, item in enumerate(items):
        path = Path(item["path"])
        if item == csv:
            continue
        role = {"solver.log": "log", "input.dat": "cell", "output.dat": "native"}.get(path.name)
        if path.suffix.casefold() == ".cif":
            role, material = "cif", path.stem
        elif role:
            material = path.parent.name
        else:
            raise ValueError("unsupported native file")
        if not re.fullmatch("[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", material) or (material, role) in bound:
            raise ValueError("ambiguous material or role")
        bound[material, role] = f"/inputs/source{i}.log"
        paths.append(
            dict(path=str(path), input_id=f"source{i}", format="text", expected_sha256=item["sha256"])
        )
    selected = [k for k in ("--results", "--native", "--input", "--input-csv") if k in flags]
    if positional and not selected:
        argv.extend(("/inputs/source.csv", "/output/result.csv"))
    elif positional or len(selected) != 1:
        raise ValueError("ambiguous CSV argument")
    else:
        argv += [selected[0], "/inputs/source.csv"]
    grouped = {}
    for name, shape in shapes.items():
        if shape.get("action") != "append" or shape.get("nargs") != 3:
            continue
        fields = shape.get("metavar")
        if not isinstance(fields, tuple) or len(fields) != 3 or fields[0].upper() not in ("ID","MATERIAL","MOF"):
            continue
        roles = {"OUTPUT_DAT": "native", "SOLVER_LOG": "log", "INPUT_DAT": "cell", "CIF": "cif"}
        if name.startswith("--") and all(col.upper() in roles for col in fields[1:]):
            grouped[name] = tuple(roles[col.upper()] for col in fields[1:])
    if grouped:
        ((name, roles),) = grouped.items()
        materials = sorted({material for material, _ in bound})
        if len(set(roles)) != 2 or set(bound) != {(m, r) for m in materials for r in roles}:
            raise ValueError("material input group is incomplete")
        for material in materials:
            argv.extend([name, material, *(bound[material, role] for role in roles)])
        bound = {}
    for material, role in sorted(bound):
        flag = f"--{material.lower()}-{role}"
        if flag in flags:
            argv.extend((flag, bound[material, role]))
        elif role == "log" and "--structure" in flags:
            argv.extend(("--structure", material, bound[material, "cif"], bound[material, "log"]))
        elif role == "cif" and "--structure" in flags:
            continue
        elif role == "cell" and "--cell" in flags:
            argv.extend(("--cell", material, bound[material, role]))
        elif role == "log" and ("--solver-log" in flags or "--log" in flags):
            name = "--solver-log" if "--solver-log" in flags else "--log"
            if shapes[name].get("metavar") in ("MATERIAL=PATH", "ID=PATH", "MOF=PATH"):
                argv.extend([name, material + "=" + bound[material, role]])
            else:
                argv.extend([name, material, bound[material, role]])
        else:
            raise ValueError("unsupported file mapping")
    if "--structure" in flags or "--bulk-density" in flags:
        (parent,) = node["contract"]["depends_on"]
        producer = workflow["nodes"][parent]
        if producer["contract"]["tool"] != "run_cdft" or producer.get("status") != "succeeded":
            raise ValueError("no finished cDFT producer")
        args = producer.get("effective_arguments") or producer["contract"]["arguments"]
        (gas,) = args.get("gases") or [args.get("gas")]
        (bulk,) = args["bulk_densities"]
        (job,) = producer["job_ids"]
        for flag, value in (
            ("--gas", gas),
            ("--temperature", args.get("temperature")),
            ("--bulk-density", bulk),
            ("--ngrid", args.get("ngrid")),
            ("--dl", args.get("dl")),
            ("--job-id", job),
        ):
            if flag in flags:
                if value is None or not re.fullmatch("[A-Za-z0-9.+-]{1,40}", str(value)):
                    raise ValueError("unsupported scalar")
                argv.extend((flag, str(value)))
    if positional:
        return argv, paths, "result.csv"
    if "--out" not in flags and "--output" not in flags:
        raise ValueError("unknown output argument")
    databases = [
        a
        for a in source["artifact_observations"]
        if Path(a["path"]).suffix.lower() in (".sqlite", ".sqlite3", ".db")
    ]
    if databases:
        (csv_out,) = [
            Path(a["path"]).name for a in source["artifact_observations"] if a["path"].endswith(".csv")
        ]
        return argv + ["--out" if "--out" in flags else "--output", "/tmp/replayed"], paths, csv_out
    return argv + ["--output" if "--output" in flags else "--out", "/output/result.csv"], paths, "result.csv"


def _differing_columns(original, replay):
    """Report only column indexes. A single mismatch still fails byte identity."""
    import csv
    import io

    if max(len(original), len(replay)) > 256 * 1024:
        return None
    try:
        left, right = (
            list(csv.reader(io.StringIO(raw.decode("utf-8-sig")), strict=True))
            for raw in (original, replay)
        )
    except (csv.Error, UnicodeError):
        return None
    if not left or len(left) != len(right) or left[0] != right[0] or not 1 <= len(left[0]) <= 128:
        return None
    if any(len(row) != len(left[0]) for row in left + right):
        return None
    return [i for i in range(len(left[0])) if any(a[i] != b[i] for a, b in zip(left, right))]


def _replay(root, source, node, workflow, script, table, code):
    from .plot_sandbox import _read, plot_result_code

    argv, inputs, output_name = _argv(code, node, source, workflow)
    # Only use virtual paths. Isolate globals from the replaying host process.
    wrapper = (
        "import sys\nsys.argv="
        + repr(argv)
        + "\nexec(compile("
        + repr(code)
        + ",'analysis.py','exec'),{'__name__':'__main__','__file__':'analysis.py'})\n"
    )
    if "/tmp/replayed" in argv:
        wrapper += (
            "import shutil\nshutil.copyfile("
            + repr("/tmp/replayed/" + output_name)
            + ",'/output/result.csv')\n"
        )
    dest = root / "evidence" / ("cli-replay-" + uuid.uuid4().hex)
    result = plot_result_code(
        wrapper,
        input_files=inputs,
        output_dir=str(dest),
        owned_root=root,
        timeout_seconds=10,
        _owner=dict(username=root.parent.name, conv_id=root.name),
        _mode="data",
        _declared_outputs=[dict(name="result.csv", format="csv")],
    )
    if (
        not result.get("ok")
        or result.get("exit_code") != 0
        or result["sandbox"]["os_isolated"] is not True
        or result["sandbox"]["network"] is not False
        or [i["sha256"] for i in result["inputs"]] != [i["expected_sha256"] for i in inputs]
    ):
        return None
    (output,) = result["artifacts"]
    replay = _read(root, Path(output["path"]), 8 * 1024**2)
    if hashlib.sha256(replay).hexdigest() != output["sha256"]:
        return None
    evidence = dest / "execution.json"
    expected = _read(root, Path(table["path"]), 8 * 1024**2)
    if hashlib.sha256(expected).hexdigest() != table["sha256"]:
        return None
    return dict(
        changed_column_indexes_zero_based=_differing_columns(expected, replay),
        delivered_script_matches_origin=(
            script["sha256"] == (source.get("script_source") or {}).get("sha256")
            if source.get("script_source")
            else None
        ),
        replayed_delivered_source=True,
        external_host_execution_verified=False,
        scope="Separate isolated CLI replay of delivered code on listed original inputs only. "
        "No external installation or independent scientific validation is inferred.",
        argv=argv,
        script_sha256=script["sha256"],
        input_sha256=inputs[0]["expected_sha256"],
        ordered_input_hashes=[i["expected_sha256"] for i in inputs],
        expected_sha256=table["sha256"],
        exit_code=0,
        identical_csv=output["sha256"] == table["sha256"],
        scientific_acceptance=False,
        output=dict(path=output["path"], sha256=output["sha256"]),
        receipt=dict(
            path=str(evidence), sha256=hashlib.sha256(_read(root, evidence, 1024**2)).hexdigest()
        ),
    )


def verify_export(root, source, node, goal, *, workflow=None):
    """The delivered file, the original script and any successful replay remain distinct."""
    if not re.search(r"可复用|可重用|reusable|command.line|命令行", goal or "", re.I):
        return None
    if not (os.environ.get("BIMEM_SANDBOX_ALLOW_LOCAL") == "1" or os.environ.get("SLURM_JOB_ID")):
        return None
    try:
        from .plot_sandbox import _read

        root = Path(root)
        if (
            node["status"] != "succeeded"
            or node["contract"]["tool"] != "run_analysis_sandbox"
            or node["contract"]["arguments"].get("network_access") is not False
            or source["evidence_scope"] != "sandbox_derived_artifacts"
        ):
            return None
        outputs = source["artifact_observations"]
        (script,) = [x for x in outputs if x["path"].endswith(".py")]
        (table,) = [x for x in outputs if x["path"].endswith(".csv")]
        code = _read(root, Path(script["path"]), 56000)
        if (
            hashlib.sha256(code).hexdigest() != script["sha256"]
            or b"argparse" not in code
            or b"__main__" not in code
        ):
            return None
        return _replay(root, source, node, workflow, script, table, code)
    except (ValueError, KeyError, OSError, AttributeError, TypeError, RuntimeError, SyntaxError):
        return None
