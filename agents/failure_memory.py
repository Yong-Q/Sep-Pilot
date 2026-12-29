"""Account-scoped, bounded failure signatures. Hints never grant execution."""

from __future__ import annotations
import hashlib
import json
import os
import stat
import time
from .state_io import json_transaction

# Never forward text from a log, file, user, or an older model turn.
_HINTS = {
    "units": "Read the exact source headers before declaring units. Distinguish input from derived columns.",
    "outputs": "Check declared filenames, CSV columns and formats. Keep generated caches outside the output directory.",
    "dependency": "Check imports inside the current sandbox. Verify a replacement against the original calculation.",
    "script": "Check the actual isolated traceback and test the repaired script against the same inputs.",
    "charge": "Check the selected guest model and actual CIF charge columns. Do not invent charges.",
    "grid": "Check realized grid axes against solver constraints before submission. Preserve requested science.",
    "resources": "Compare measured resource needs with the binding and limits before retrying.",
    "timeout": "Compare per-case timeout with allocated walltime and preserve time for collection.",
    "mount": "Use declared sandbox mounts: text inputs use .log even for source .dat files. Check /inputs/audit.json before parsing.",
    "path": "Use the verified upstream receipt and attempt directory. Do not guess the result path.",
    "schema": "Read the current registered tool schema before emitting a corrected call.",
}
_MAX_KEYS = 96
_MAX_SEEN = 512


def signature(tool, message):
    text = str(message)[:4096].casefold()
    if "unresolved sandbox input" in text or (
        "no such file" in text and "/inputs/" in text
    ):
        return "mount"
    for name, patterns in (
        (
            "units",
            (
                "units must name",
                "units reference unknown",
                "align units",
                "paired_units",
            ),
        ),
        (
            "outputs",
            (
                "data_output_contract",
                "invalid required csv",
                "output membership",
                "sandbox_output_declaration",
            ),
        ),
        ("dependency", ("modulenotfounderror", "no module named")),
        ("charge", ("framework_charges_required", "_atom_site_charge")),
        ("grid", ("cdft_grid_unsupported",)),
        ("resources", ("out_of_memory", "oom_kill")),
        ("timeout", ("timeout cannot exceed", "time limit", "timeout_seconds must", "timed out")),
        ("path", ("no such file", "file not found", "sandbox_script_path")),
        ("schema", ("schema_validation", "parameter validation failed")),
    ):
        if any(p in text for p in patterns):
            return name
    if tool == "run_analysis_sandbox" and "data_execution_failed" in text:
        return "script"
    return None


def _shape(args):
    if not isinstance(args, dict):
        return "plain"
    if args.get("network_access") is True:
        return "online"
    if args.get("cif_dir") or len(args.get("input_files") or []) > 1:
        return "batch"
    if args.get("input_files") or args.get("data_csv"):
        return "table"
    return "plain"


def _events(session, state, delivery):
    bound = {
        b.get("step_id"): b.get("token") for b in delivery.get("native_bindings") or []
    }
    verified = (
        delivery.get("phase") == "published"
        and delivery.get("review_status") == "verified"
        and delivery.get("publication_id")
        and delivery["publication_id"] == delivery.get("draft_id")
        and delivery.get("runtime_completed")
        and not delivery.get("source_gaps")
        and delivery.get("review_receipt_sha256")
        and state.get("status") == "completed"
        and delivery.get("username") == state.get("username")
        and delivery.get("conv_id") == state.get("conv_id")
    )
    for key, node in (state.get("nodes") or {}).items():
        tool = node.get("contract", {}).get("tool")
        if not tool or not node.get("token"):
            continue
        result = node.get("result") or {}
        if not isinstance(result, dict):
            result = {}
        shape = _shape(node["contract"].get("arguments"))
        attempts = (
            (result.get("correction_attempts") or [])
            if tool == "run_analysis_sandbox"
            else []
        )
        if not any(a.get("error_kind") for a in attempts) and node.get("status") in {
            "failed",
            "validation_failed",
        }:
            kind = signature(
                tool,
                [result.get("error_code"), result.get("error_kind"), node.get("error")],
            )
            if kind:
                yield tool, kind, shape, node["token"], False
        if tool != "run_analysis_sandbox":
            continue
        for ix, a in enumerate(attempts):
            if not a.get("error_kind"):
                continue
            kind = signature(tool, [a.get("diagnostic"), a.get("error_kind")])
            if not kind:
                continue
            success = bool(
                verified
                and node.get("status") == "succeeded"
                and bound.get(key) == node["token"]
                and result.get("ok") is True
                and result.get("sandbox", {}).get("os_isolated") is True
                and result.get("producer")
                == {"step_id": key, "runtime_token": node["token"]}
                and ix < len(attempts) - 1
                and attempts[-1].get("exit_code") == 0
                and len(a.get("script_sha256", "")) == 64
                and len(result.get("script_sha256", "")) == 64
                and a.get("script_sha256") != result.get("script_sha256")
                and attempts[-1].get("script_sha256") == result.get("script_sha256")
            )
            yield tool, kind, shape, node["token"] + ":" + str(ix), success
    for entry in session.memory.tool_call_log[-64:]:
        if (
            entry.get("tool") != "propose_workflow_patch"
            or not entry.get("failed")
            or not entry.get("call_id")
        ):
            continue
        kind = signature(entry["tool"], entry.get("result_preview"))
        if kind:
            yield entry["tool"], kind, "plain", entry["call_id"], False


def _path(lib):
    return lib.path.with_name("failure-hints-" + lib.account + ".json")


def remember(session, delivery):
    """Called after durable conversation publication. No operation on a missing library."""
    lib = getattr(session, "_recipe_library", None)
    try:
        if not lib or not lib.is_current():
            return 0
        calls = session.memory.tool_call_log
        if not calls and not delivery.get("native_bindings"):
            return 0
        state = lib._state(lib.conv_id) or {}
        if state and (state.get("username"), state.get("conv_id")) != (
            lib.username,
            lib.conv_id,
        ):
            return 0
        events = list(_events(session, state, delivery))
        if not events:
            return 0
        count = 0
        with json_transaction(_path(lib)) as data:
            if not lib.is_current() or data.get("account", lib.account) != lib.account:
                return 0
            data["account"] = lib.account
            seen = data.setdefault("seen", {})
            rows = data.setdefault("rows", {})
            for tool, kind, shape, event, verified in events:
                if not session.registry.get(tool):
                    continue
                token = hashlib.sha256(
                    (lib.conv_id + "|" + event + "|" + kind).encode()
                ).hexdigest()
                if token in seen and (seen[token] or not verified):
                    continue
                key = tool + "|" + kind + "|" + shape
                row = rows.setdefault(key, dict(failures=0, corrected=0, recurrences=0))
                if token not in seen:
                    row["failures"] += 1
                    row["recurrences"] += int(row["corrected"] > 0)
                if verified and row["corrected"] < row["failures"]:
                    row["corrected"] += 1
                row["updated"] = time.time()
                seen[token] = verified
                count += 1
            data["rows"] = dict(
                sorted(rows.items(), key=lambda item: item[1]["updated"])[-_MAX_KEYS:]
            )
            data["seen"] = dict(list(seen.items())[-_MAX_SEEN:])
        return count
    except (KeyError, TypeError, ValueError, OSError, AttributeError, RuntimeError):
        return 0


def project_hints(session, state, cards):
    lib = getattr(session, "_recipe_library", None)
    try:
        if not lib or not lib.bound(session, state):
            return ""
        tools = {tool for card in cards for tool in card["tools"]}
        active = set()
        recent = set()
        for node in (state.get("nodes") or {}).values():
            if node.get("status") == "succeeded":
                continue
            contract = node.get("contract", {})
            tool = contract.get("tool")
            active.add((tool, _shape(contract.get("arguments"))))
            if node.get("error"):
                recent.add((tool, signature(tool, node["error"])))
        # A planning failure can occur before the first node exists.
        for call in reversed(getattr(session.memory, "tool_call_log", [])[-4:]):
            if call.get("tool") == "propose_workflow_patch":
                if call.get("failed"):
                    active.add(("propose_workflow_patch", "plain"))
                    recent.add(
                        (
                            "propose_workflow_patch",
                            signature(
                                "propose_workflow_patch", call.get("result_preview")
                            ),
                        )
                    )
                break
        if not tools and not active:
            return ""
        with os.fdopen(
            os.open(_path(lib), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb"
        ) as f:
            st = os.fstat(f.fileno())
            if (
                not stat.S_ISREG(st.st_mode)
                or st.st_size > 98304
                or st.st_nlink != 1
                or st.st_uid != os.getuid()
            ):
                return ""
            data = json.loads(f.read(98305))
        if data.get("account") != lib.account or len(data["rows"]) > _MAX_KEYS:
            return ""
        active_tools = {tool for tool, _ in active}
        ranked = []
        for key, row in data["rows"].items():
            tool, kind, shape = key.split("|")
            # An active contract is more specific than a general skill card.
            # Never mix online, batch and single-file failures when the shape
            # is known. A matching live error can still recover a useful hint.
            current_error = (tool, kind) in recent
            exact_shape = (tool, shape) in active
            if not current_error and not exact_shape:
                if tool in active_tools or tool not in tools:
                    continue
            if kind not in _HINTS or not session.registry.get(tool):
                continue
            if not all(
                type(row[k]) is int and 0 <= row[k] <= 10**9
                for k in ("failures", "corrected", "recurrences")
            ):
                continue
            rank = (
                current_error,
                exact_shape,
                row["corrected"] > 0,
                row["recurrences"] > 0,
                row["updated"],
            )
            ranked.append((rank, tool, kind, row))
        hints = []
        used = set()
        for _, tool, kind, row in sorted(ranked, key=lambda x: x[0], reverse=True):
            if (tool, kind) in used:
                continue
            used.add((tool, kind))
            hints.append(
                f"{tool}: {_HINTS[kind]} (observed {row['failures']}, reviewed corrections {row['corrected']})"
            )
            if len(hints) == 3:
                break
        if not hints or not lib.is_current():
            return ""
        return (
            "\n[Prior failure patterns, advisory only. Recheck current inputs.]\n"
            + "\n".join(hints)
            + "\n"
        )
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError):
        return ""
