"""Verify one requested two-argument CSV command in an offline, owned sandbox."""

import hashlib
import os
from pathlib import Path
import re
import uuid


def verify_export(root, source, node, goal):
    """Exact replay only. This check can neither submit work nor accept science."""
    if not re.search(r"可复用|可重用|reusable|command.line|命令行", goal or "", re.I):
        return None
    if not (
        os.environ.get("BIMEM_SANDBOX_ALLOW_LOCAL") == "1"
        or os.environ.get("SLURM_JOB_ID")
    ):
        return None
    try:
        from .plot_sandbox import _read, plot_result_code

        root = Path(root)
        if (
            node["status"] != "succeeded"
            or node["contract"]["tool"] != "run_analysis_sandbox"
            or node["contract"]["arguments"].get("network_access") is not False
            or source["evidence_scope"] != "sandbox_derived_artifacts"
        ):
            return None
        (inp,) = source["input_sources"]
        outputs = source["artifact_observations"]
        (script,) = [x for x in outputs if x["path"].endswith(".py")]
        (table,) = [x for x in outputs if x["path"].endswith(".csv")]
        if not inp["path"].endswith(".csv"):
            return None
        code = _read(root, Path(script["path"]), 56000)
        if (
            hashlib.sha256(code).hexdigest() != script["sha256"]
            or b"argparse" not in code
            or b"__main__" not in code
        ):
            return None
        # Keep the supplied module unmodified. The wrapper gives argparse
        # two virtual paths, never host paths or user-provided arguments.
        wrapper = (
            "import sys\nsys.argv=['analysis.py','/inputs/source.csv','/output/result.csv']\n"
            "exec(compile("
            + repr(code)
            + ",'analysis.py','exec'),{'__name__':'__main__',"
            "'__file__':'analysis.py'})\n"
        )
        dest = root / "evidence" / ("cli-replay-" + uuid.uuid4().hex)
        result = plot_result_code(
            wrapper,
            input_files=[
                dict(
                    path=inp["path"],
                    input_id="source",
                    format="csv",
                    expected_sha256=inp["sha256"],
                )
            ],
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
            or result["inputs"][0]["sha256"] != inp["sha256"]
        ):
            return None
        (output,) = result["artifacts"]
        replay = _read(root, Path(output["path"]), 8 * 1024**2)
        if hashlib.sha256(replay).hexdigest() != output["sha256"]:
            return None
        evidence = dest / "execution.json"
        return dict(
            scope="Offline CLI replay of the delivered Python source on its original CSV only",
            argv=["analysis.py", "source.csv", "result.csv"],
            script_sha256=script["sha256"],
            input_sha256=inp["sha256"],
            expected_sha256=table["sha256"],
            exit_code=0,
            identical_csv=output["sha256"] == table["sha256"],
            scientific_acceptance=False,
            output=dict(path=output["path"], sha256=output["sha256"]),
            receipt=dict(
                path=str(evidence),
                sha256=hashlib.sha256(_read(root, evidence, 1024**2)).hexdigest(),
            ),
        )
    except (
        ValueError,
        KeyError,
        OSError,
        AttributeError,
        TypeError,
        RuntimeError,
        SyntaxError,
    ):
        return None
