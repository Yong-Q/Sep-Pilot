"""Read-only discovery of an owned, previously executed data-sandbox script."""
from __future__ import annotations

import ast
import hashlib
import os
from pathlib import Path
import re

from .local_preparation_recovery import checkpoint_call_witness
from .output_contract import output_path
from .report_recovery import _OwnedFiles, _decoded, _same
from .workflow_patch import execution_contract
from .workload_budget import _owned_fd


class _RecipeFiles(_OwnedFiles):
    """Keep discovery bounded even when an old workspace contains large files."""

    remaining = 32 * 1024**2

    def read(self, path, *, as_json=False):
        fd = _owned_fd(self.root, self.owned(path))
        try:
            info = os.fstat(fd)
            if info.st_uid != os.getuid() or info.st_nlink != 1 or info.st_size > self.remaining:
                raise ValueError("Unowned or oversized recipe evidence")
            data, fact = super().read(path, as_json=as_json)
            if info.st_ino != fact["inode"] or info.st_ctime_ns != fact["ctime_ns"]:
                raise ValueError("Recipe evidence changed")
            self.remaining -= fact["size"]
            return data, fact
        finally:
            os.close(fd)


def _script(files, result, args):
    output = files.owned(args["output_dir"])
    attempt = files.owned(result["correction_attempt_output_dir"])
    attempts = result["correction_attempts"]
    if (result["output_dir"] != str(output) or attempt.parent != output.parent
            or not 1 <= len(attempts) <= 3
            or not re.fullmatch(rf"\.sandbox-attempt-[a-f0-9]{{32}}-{len(attempts)}", attempt.name)
            or attempts[-1]["output_dir"] != str(attempt)
            or attempts[-1]["status"] != result["status"]
            or attempts[-1]["script_sha256"] != result["script_sha256"]
            or attempts[0]["script_sha256"] != hashlib.sha256(args["script"].encode()).hexdigest()):
        raise ValueError("Script is outside the accepted attempt")
    receipt, _ = files.read(output / "execution.json", as_json=True)
    # The runtime adds its implementation pins after native publication.
    if not _same(receipt, {k: v for k, v in result.items() if k != "correction_sandbox_files"}):
        raise ValueError("Published receipt changed")
    path = attempt / "script.py"
    _, script = files.read(path)
    if not 0 < script["size"] <= 65536 or script["sha256"] != result["script_sha256"]:
        raise ValueError("Published script changed")
    relative = str(path.relative_to(files.root))
    if not re.fullmatch(r"[\w./ -]{1,512}", relative):
        raise ValueError("Invalid script locator")
    return relative


def _verify_files(files, result, contract, args):
    output = files.owned(args["output_dir"])
    sources = result["inputs"]
    artifacts = result["artifacts"]
    if (not 1 <= len(sources) == len(args["input_files"]) <= 8
            or not 1 <= len(artifacts) == len(args["declared_outputs"]) <= 8
            or not _same(args["declared_outputs"], result["declared_outputs"])):
        raise ValueError("Incomplete recipe evidence")
    for source, declared in zip(sources, args["input_files"]):
        if files.owned(source["source_path"]) != files.owned(declared["path"]):
            raise ValueError("Source differs from the declared input")
        _, fact = files.read(source["source_path"])
        if fact["sha256"] != source["sha256"] or fact["size"] != source["bytes"]:
            raise ValueError("Source bytes changed")

    formats = {item["name"]: item["format"] for item in args["declared_outputs"]}
    expected = {output_path(spec, output) for spec in contract["expected_outputs"]}
    if len(formats) != len(artifacts) or len(expected) != len(artifacts):
        raise ValueError("Ambiguous recipe outputs")
    for artifact in artifacts:
        name = artifact["name"]
        path = output / "artifacts" / name
        if (Path(name).name != name or artifact["path"] != str(path)
                or formats.pop(name) != artifact["format"] or path not in expected
                or artifact["source_refs"] != [source["sha256"] for source in sources]
                or artifact["scientific_acceptance"] is not False):
            raise ValueError("Unexpected recipe output")
        _, fact = files.read(path)
        if fact["sha256"] != artifact["sha256"] or fact["size"] != artifact["bytes"]:
            raise ValueError("Output bytes changed")

    publication = result["publication"]
    if publication["protocol"] == "nfs-link-commit-v1":
        marker, fact = files.read(output / "artifacts/.publication.json", as_json=True)
        records = [{k: item[k] for k in ("name", "sha256", "bytes")} for item in artifacts]
        if (fact["sha256"] != publication["commit_sha256"] or marker["schema_version"] != 1
                or marker["protocol"] != publication["protocol"] or marker["artifacts"] != records):
            raise ValueError("Publication commit changed")
    elif publication["protocol"] != "atomic-rename-noreplace-v1":
        raise ValueError("Unknown publication protocol")


_PRIVATE = re.compile(
    r"secret|password|passwd|api[_ -]?key|access[_ -]?key|private[_ -]?key|token|authorization|bearer\s"
    r"|\b(?:sk-|gh[pousr]_|github_pat_|AKIA|eyJ)[A-Za-z0-9_.-]{8,}"
    r"|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}"
    r"|(?:https?|ftp|file|ssh)://|[A-Za-z]:[\\/]|\\\\|(?:^|[/\\])\.\.[/\\]|~[/\\]"
    r"|(?<![\w.])runs/|(?<![\w./])/(?!inputs(?:/|\b)|output(?:/|\b)|tmp(?:/|\b))[a-z_.]"
    r"|\b(?:curl|wget|netcat|urlopen|__import__)\b|\bpip\s+install\b",
    re.I,
)
_NETWORK_MODULES = {"socket", "requests", "urllib", "urllib3", "http", "httpx", "aiohttp", "ftplib",
                    "smtplib", "paramiko", "websockets", "subprocess"}


def _portable_script(script, root):
    """Conservative disclosure filter for reference text, never execution approval."""
    if len(script.encode()) > 12 * 1024:
        return False
    strings = [script]
    conversation = re.compile(r"(?<![\w-])" + re.escape(root.name) + r"(?![\w-])")
    for item in ast.walk(ast.parse(script)):
        if isinstance(item, ast.Import):
            if any(alias.name.partition(".")[0] in _NETWORK_MODULES for alias in item.names):
                return False
        elif isinstance(item, ast.ImportFrom) and (item.module or "").partition(".")[0] in _NETWORK_MODULES:
            return False
        elif isinstance(item, ast.Constant) and isinstance(item.value, (str, bytes)):
            value = item.value
            text = value.decode("utf-8") if isinstance(value, bytes) else value
            if text.startswith("/") and text.split("/", 2)[1] not in {"inputs", "output", "tmp"}:
                return False
            if ".." in Path(text).parts:
                return False
            strings.append(text)
    for value in strings:
        if (_PRIVATE.search(value) or str(root) in value or conversation.search(value)
                or re.search(r"(?:^|/|[\\'\"])\.\.(?:/|$)", value)):
            return False
    return True


def _reference(files, result, args, path, producer):
    from .plot_sandbox import _read

    attempts = result["correction_attempts"]
    if (args.get("network_access") is True or result["sandbox"]["network"] is not False
            or any(item["sandbox_network_enabled"] is not False for item in attempts)):
        return None
    raw = _read(files.root, files.root / path, 12 * 1024)
    if hashlib.sha256(raw).hexdigest() != result["script_sha256"]:
        return None
    script = raw.decode("utf-8")
    if not _portable_script(script, files.root):
        return None
    inputs = [item["format"] for item in result["inputs"]]
    outputs = [item["format"] for item in args["declared_outputs"]]
    if (not set(inputs) <= {"csv", "json", "text", "png"}
            or not set(outputs) <= {"csv", "json", "txt", "file"}):
        return None
    return dict(script=script, script_sha256=result["script_sha256"], input_formats=inputs,
                output_formats=outputs, self_corrected=len(attempts) > 1, source_sha256=producer["sha256"])


def _csv_review_table(raw):
    """Bounded untrusted data only. Never promote cells to reviewer instructions."""
    import csv
    import io

    if not 0 < len(raw) <= 8192:
        return None
    try:
        text = raw.decode("utf-8-sig")
        if any(ord(c) < 32 and c not in "\n\r\t" for c in text):
            return None
        records = list(csv.reader(io.StringIO(text), strict=True))
        if not 2 <= len(records) <= 33:
            return None
        fields, *rows = records
        if (not 1 <= len(fields) <= 32 or len(fields) != len(set(fields)) or not all(fields)
                or any(len(row) != len(fields) for row in rows)):
            return None
        # Native collectors may include absolute provenance paths alongside
        # measurements. Never forward those columns or dereference the paths.
        omit = [i for i, key in enumerate(fields)
                if re.fullmatch(r"(?:[A-Za-z0-9]+_)*(?:path|filename|directory)", key, re.I)]
        keep = [i for i in range(len(fields)) if i not in omit]
        if not keep or any(_PRIVATE.search(k) for k in fields):
            return None
        visible = [[r[i] for i in keep] for r in records]
        if (any(len(cell) > 160 or cell.lstrip().startswith(("=", "@")) or _PRIVATE.search(cell)
                for row in visible for cell in row)
                or _PRIVATE.search("\n".join(",".join(row) for row in visible))):
            return None
        return dict(columns=visible[0], rows=visible[1:], complete=not omit,
                    trusted_instructions=False, **({'omitted_column_count': len(omit)} if omit else {}))
    except (UnicodeError, csv.Error):
        return None


def _review_inputs(files, sources, budget):
    """Keep source bindings even when a preview is oversized or unsuitable."""
    from .report_authoring import _read

    observations = []
    for item in sources:
        entry = {"path": item["source_path"], "sha256": item["sha256"]}
        observations.append(entry)
        if item.get("format") != "csv" or item["bytes"] > min(8192, budget):
            continue
        raw, fact = _read(files.root, item["source_path"], {"bytes": 0})
        if fact["sha256"] != item["sha256"] or len(raw) != item["bytes"]:
            raise ValueError("CSV input changed before answer review")
        budget -= len(raw)
        table = _csv_review_table(raw)
        if table:
            entry["untrusted_csv_data"] = table
    return observations


def _candidate(files, owner, step, node, output_format, *, review=False, remaining=0, reference=False):
    contract = node["contract"]
    args = node.get("effective_arguments") or contract["arguments"]
    ref = node["result_ref"]
    call_id = ref["call_id"]
    if (not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", call_id)
            or ref["evidence_path"] != str(files.root / "evidence" / (call_id + ".json"))):
        return None
    call, producer = files.read(ref["evidence_path"], as_json=True)
    result = _decoded(call["result"])
    if (not _same(args["declared_outputs"], contract["arguments"]["declared_outputs"])
            or args["output_dir"] != contract["arguments"]["output_dir"]
            or args["script"] != contract["arguments"]["script"]
            or call["call_id"] != call_id or call["tool"] != contract["tool"] or call["failed"] is not False
            or not _same(call["params"], args) or not _same(result, _decoded(node["result"]))
            or result["ok"] is not True or result["status"] != "data_ready_needs_review"
            or result["scientific_acceptance"] is not False or result["owner"] != owner
            or result["producer"] != {"step_id": step, "runtime_token": node["token"]}
            or result["sandbox"]["os_isolated"] is not True or result["exit_code"] != 0):
        return None
    checkpoint_call_witness(files, ref["checkpoint_path"], call, step_id=step, require_result_hash=True)
    script = _script(files, result, args)
    _verify_files(files, result, contract, args)
    if reference:
        return _reference(files, result, args, script, producer)
    if review:
        if producer["size"] > min(remaining, 2 * 1024**2):
            return None
        observations = []
        preview_budget = 8192
        for artifact in result["artifacts"]:
            observation = {k: artifact[k] for k in ("path", "sha256", "bytes", "format")}
            if artifact["format"] in {"csv", "json", "txt"} and artifact["bytes"] <= preview_budget:
                from .report_authoring import _read
                raw, fact = _read(files.root, artifact["path"], {"bytes": 0})
                if fact["sha256"] != observation["sha256"]:
                    return None
                observation["untrusted_data"] = raw.decode("utf-8")
                preview_budget -= len(raw)
            observations.append(observation)
        attempts = [{key: attempt[key] for key in ('attempt', 'status', 'exit_code', 'error_kind', 'diagnostic')
                     if key in attempt} for attempt in result.get('correction_attempts', [])[:3]]
        return dict(step_id=step, path=ref["evidence_path"], sha256=producer["sha256"],
                    call_id=call_id, attempt_id=node.get("attempt_id"), job_ids=[],
                    artifact_observations=observations, evidence_scope="sandbox_derived_artifacts",
                    source_steps=contract.get("depends_on", []), method_facts={},
                    sandbox_correction_attempts=attempts,
                    input_sources=_review_inputs(files, result["inputs"], min(8192, remaining - producer["size"])),
                    script_source={"path": str(files.root / script), "sha256": result["script_sha256"]},
                    typed_scientific_facts_available=False, scientific_acceptance=False), producer["size"]
    return dict(step_id=step, script_path=script, script_sha256=result["script_sha256"],
                output_format=output_format, input_count=len(result["inputs"]),
                output_count=len(result["artifacts"]), execution_authority=False,
                scientific_acceptance=False)


def sandbox_review_source(root, state, step, remaining):
    """Re-open one referenced output set without granting scientific acceptance."""
    return _lookup(root, state, None, selected=step, remaining=remaining)


def sandbox_recipe_candidate(root, state, output_format):
    return _lookup(root, state, output_format)


def sandbox_recipe_reference(root, state, step):
    """Return only the selected owned offline script as untrusted reference data."""
    if not isinstance(step, str) or not step:
        return None
    return _lookup(root, state, None, selected=step, reference=True)


def _lookup(root, state, output_format, *, selected=None, remaining=0, reference=False):
    """Return at most one locator from a server-owned root and current runtime snapshot."""
    try:
        owner = {key: state[key] for key in ("username", "conv_id")}
        goal = state["goal_contract"]
        if (not all(isinstance(v, str) and v not in {"", ".", ".."} for v in owner.values())
                or (selected is None and output_format not in {"json", "csv", "txt", "file"})
                or not Path(root).is_absolute() or state["plan_version"] != goal["approved_plan_version"]
                or not 0 < len(state["nodes"]) <= 256):
            return None
        for step, node in reversed(state["nodes"].items()):
            if selected is not None and step != selected:
                continue
            contract = node["contract"]
            if (node["status"] != "succeeded" or node.get("phase") != "finish"
                    or not node.get("token") or node.get("tool_returned") is not True
                    or contract["tool"] != "run_analysis_sandbox" or contract["step_id"] != step
                    or not re.fullmatch(r"[\w.-]{1,128}", step)
                    or (selected is None and not any(item["format"] == output_format
                        for item in contract["arguments"]["declared_outputs"]))):
                continue
            approved, = [item for item in goal["approved_nodes"] if item["step_id"] == step]
            if not _same(execution_contract(approved), execution_contract(contract)):
                return None
            files = _RecipeFiles(root, owner)
            try:
                return _candidate(files, owner, step, node, output_format,
                                  review=selected is not None, remaining=remaining, reference=reference)
            finally:
                files.close()
    except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError, RecursionError, SyntaxError, RuntimeError):
        return None
    return None
