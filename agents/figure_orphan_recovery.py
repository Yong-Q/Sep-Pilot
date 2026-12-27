"""One bounded restart after a figure worker died before any sandbox attempt."""
import copy
import ctypes
import hashlib
import os
from pathlib import Path
import stat
import time

from .report_authoring import _open_parent, _relative
from .report_bounded_retry import _missing_owned_output, _source_state_and_jobs
from .report_recovery import _context, _same
from .state_io import json_transaction
from .workflow_user_control import workflow_control_guard


_REASON = "dead worker requires dispatch reconciliation"
_ORPHAN = "worker disappeared; unknown mutations are never redispatched"
_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


def _dead(pid):
    if type(pid) is not int or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def _empty_directory(parent, name):
    fd = os.open(name, _FLAGS, dir_fd=parent)
    try:
        info = os.fstat(fd)
        with os.scandir(fd) as entries:
            if (info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o700
                    or next(entries, None) is not None):
                raise ValueError("Figure directory is not an empty private directory")
        return dict(device=info.st_dev, inode=info.st_ino, mtime_ns=info.st_mtime_ns)
    finally:
        os.close(fd)


def _retain(parent, name, archive, identity):
    """Replay a journaled rename only when the original directory is still identifiable."""
    try:
        actual = _empty_directory(parent, name)
    except FileNotFoundError:
        actual = _empty_directory(parent, archive)
        if actual != identity:
            raise ValueError("Archived figure attempt changed")
        return
    if actual != identity:
        raise ValueError("Figure attempt changed before recovery")
    rename = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
    if rename is None:
        raise OSError("Atomic no-replace rename unavailable")
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    if rename(parent, os.fsencode(name), parent, os.fsencode(archive), 1) != 0:
        raise OSError(ctypes.get_errno(), "Cannot preserve original figure attempt")
    os.fsync(parent)
    if _empty_directory(parent, archive) != identity:
        raise ValueError("Figure attempt changed during recovery")


def _checkpoint(files, state, step, node):
    """The plot bridge checkpoints its model reply before invoking the sandbox."""
    path = files.root / "workers" / hashlib.sha256(step.encode()).hexdigest()[:24] / "session_checkpoint.json"
    if str(path) != node.get("checkpoint_path"):
        raise ValueError("Unexpected figure worker checkpoint")
    saved, fact = files.read(path, as_json=True)
    owner = dict(username=state["username"], conv_id=state["conv_id"], step_id=step)
    context = saved["context"]
    if (saved["owner"] != owner or saved["checkpoint_reason"] != "before_assigned_tool"
            or saved["checkpoint_at"] < node["started_at"] or saved["memory"]["tool_call_log"] != []
            or not _same(saved["goal_contract"], state["goal_contract"])
            or not _same(context["assigned_node"], node["contract"])):
        raise ValueError("Stale or used figure worker checkpoint")
    for stage in ("plot", "visual"):
        key = hashlib.sha256(f"report-stage:{step}:{node['token']}:{stage}".encode()).hexdigest()[:24]
        if not _missing_owned_output(files, files.root / "workers" / key / "session_checkpoint.json"):
            raise ValueError("A figure model stage already returned")
    if set(context["dependency_results"]) != set(node["contract"]["depends_on"]):
        raise ValueError("Figure source membership changed")
    for dep in node["contract"]["depends_on"]:
        source = state["nodes"][dep]
        bound = context["dependency_results"][dep]
        if (not source.get("result_ref", {}).get("call_id")
                or any(bound.get(k) != v for k, v in source["result_ref"].items())
                or bound["job_ids"] != source.get("job_ids", [])
                or bound["path_manifest"] != source.get("path_manifest")
                or bound["status"] != "succeeded"):
            raise ValueError("Original figure source changed")
    return fact["sha256"]


def _revised_goal_proof(files, state, node, goal, message):
    """Require an authenticated, durable replacement goal under the same approved DAG."""
    from .goal_contract import GoalContract

    saved = state["goal_contract"]
    text = message["text"]
    stamp = message["time"]
    if (type(stamp) not in (int, float) or not node["updated_at"] < stamp <= time.time() + 1
            or not isinstance(text, str) or not text.strip() or text != goal["active_goal"]
            or text == saved["active_goal"] or message["goal_version"] != goal["version"]
            or goal["version"] != saved["version"] + 1
            or goal["directives"] != saved["directives"] + [text]
            or not _same(goal["approved_nodes"], saved["approved_nodes"])
            or goal["approved_plan_version"] != state["plan_version"]):
        raise ValueError("A newer authenticated goal for this plan is required")
    replay = GoalContract.from_dict(copy.deepcopy(saved))
    if not replay.apply_user_message(text) or not _same(replay.to_dict(), goal):
        raise ValueError("Goal change does not follow from the authenticated message")
    main, fact = files.read(files.root / "session_checkpoint.json", as_json=True)
    if (main["owner"] != {k: state[k] for k in ("username", "conv_id")}
            or main["checkpoint_at"] < stamp or not _same(main["goal_contract"], goal)
            or not _same(main["context"]["last_authenticated_user_input"], message)):
        raise ValueError("Main checkpoint does not witness the goal change")
    return dict(goal_version=goal["version"], main_checkpoint_sha256=fact["sha256"],
                directive_sha256=hashlib.sha256(text.encode()).hexdigest(), authenticated_at=stamp)


def _recover(runtime, step, token, goal, valid, *, commit, revision=None):
    from .parallel_workflow import _execution_status, conflicts

    with json_transaction(runtime.store.path) as data:
        state = data["workflows"][runtime.workflow_id]
        if (state["username"], state["conv_id"]) != (runtime.username, runtime.conv_id):
            return None
        node, contract, _, files, _ = _context(state, step, runtime.root, goal)
        try:
            args = contract["arguments"]
            output = Path(args["output_dir"])
            pid = node["owner_pid"]
            leases = data["leases"]
            expected = dict(workflow_id=runtime.workflow_id, step_id=step, owner_pid=pid,
                            resources=contract["resources"])
            blocker = dict(kind="reconciliation", reason=_REASON)
            if (not valid() or not _same(state["goal_contract"], goal) or state.get("user_paused")
                    or node.get("token") != token or not _dead(pid)
                    or contract["step_id"] != step or contract["tool"] != "generate_result_figures"
                    or not output.is_absolute() or node.get("effective_arguments", args) != args
                    or node["status"] != "uncertain" or node.get("error") != _ORPHAN
                    or state["status"] != "needs_user" or state.get("pause_kind") != blocker["kind"]
                    or state.get("pause_reason") != _REASON or state.get("branch_blockers") != {step: blocker}
                    or node.get("dispatch_phase") != "entered_tool" or node.get("tool_returned") is not False
                    or any(node.get(k) for k in ("job_ids", "attempt_id", "recovery_key", "result",
                                                 "result_ref", "artifacts", "evidence_call", "figure_orphan_recovery"))
                    or node.get("output_baseline") != {str(output): None}
                    or not args.get("source_steps") or not set(args["source_steps"]) <= set(contract["depends_on"])
                    or not contract.get("expected_outputs") or any(
                        spec.get("kind") != "directory" or spec.get("path") != str(output)
                        for spec in contract["expected_outputs"])
                    or leases.get(token) != expected
                    or {"mode": "write", "key": "path:" + str(output)} not in contract["resources"]):
                return None
            for key, lease in leases.items():
                if key == token:
                    continue
                if ((lease.get("workflow_id"), lease.get("step_id")) == (runtime.workflow_id, step)
                        or any(conflicts(a, b) for a in contract["resources"] for b in lease["resources"])):
                    return None
            checkpoint = _checkpoint(files, state, step, node)
            _source_state_and_jobs(runtime, state, step)
            parent, name = _open_parent(files.root, _relative(files.root, output))
            try:
                archive = ".interrupted-figure-" + hashlib.sha256(token.encode()).hexdigest()[:24]
                proof = dict(previous_token=token, owner_pid=pid, checkpoint_sha256=checkpoint,
                             archive=str(output.with_name(archive)), no_scientific_resubmission=True)
                journal = node.get("figure_recovery_intent")
                if revision is not None:
                    # No rename, retry or execution authority crosses a goal change.
                    if journal or not commit:
                        return None
                    changed = _revised_goal_proof(files, state, node, *revision)
                    identity = _empty_directory(parent, name)
                    if (identity["mtime_ns"] / 1e9 < node["started_at"]
                            or _empty_directory(parent, name) != identity or not valid()):
                        return None
                    retirement = dict(previous_token=token, owner_pid=pid, checkpoint_sha256=checkpoint,
                                      directory=identity, output_dir=str(output), revision=changed,
                                      previous_dispatch_phase=node["dispatch_phase"], sandbox_executed=False,
                                      retry_granted=False, scientific_acceptance=False)
                    node.update(status="failed", phase="stopped", dispatch_phase="retired_before_sandbox",
                                figure_retirement=retirement,
                                error="Figure authoring interrupted before sandbox execution. Replan required.")
                    leases.pop(token)
                    state["branch_blockers"].pop(step)
                    state.update(status="needs_user", pause_kind="user_change",
                                 pause_reason="Interrupted figure retired. A revised approved plan is required.")
                    return retirement
                if not commit:
                    if journal:
                        return journal
                    identity = _empty_directory(parent, name)
                    if (identity["mtime_ns"] / 1e9 < node["started_at"] or not valid()
                            or not _missing_owned_output(files, output.with_name(archive))):
                        return None
                    node["figure_recovery_intent"] = dict(proof, directory=identity)
                    return node["figure_recovery_intent"]
                if not journal or journal != dict(proof, directory=journal["directory"]) or not valid():
                    return None
                _retain(parent, name, archive, journal["directory"])
                if not valid() or not _missing_owned_output(files, output):
                    return None
            finally:
                os.close(parent)
            history = copy.deepcopy(node.get("attempt_history", []))
            history.append({key: value for key, value in node.items() if key != "attempt_history"})
            state["nodes"][step] = dict(contract=contract, status="pending", messages=node.get("messages", {}),
                                        attempt_history=history, figure_orphan_recovery=journal)
            leases.pop(token)
            state["branch_blockers"].pop(step)
            state.pop("pause_kind")
            state.pop("pause_reason")
            state["status"] = _execution_status(state["nodes"])
            return journal
        finally:
            files.close()


def recover_empty_figure(runtime, step, node, control_valid=None, *, previous_goal=None):
    """Leave unknown writers and partially rendered outputs in reconciliation."""
    main = runtime.main
    guard = workflow_control_guard(main, runtime.username, runtime.conv_id)
    goal = main.goal_contract.to_dict()
    revision = None
    if previous_goal is not None:
        if (not callable(getattr(main, "_native_workflow_control", None))
                or previous_goal.get("version") == goal.get("version")):
            return None
        message = copy.deepcopy(main.context.get("last_authenticated_user_input"))
        if not isinstance(message, dict):
            return None
        revision = goal, message

    def valid():
        pending = getattr(main, "_pending_user_interaction", None)
        return (runtime.main is main and guard() and (control_valid is None or control_valid())
                and not main._pending_workflow_patch and not main._awaiting_plan_approval
                and (not pending or pending.get("tool") == "lifecycle_wait")
                and main.goal_contract.to_dict() == goal and step not in runtime.futures
                and (revision is None or main.context.get("last_authenticated_user_input") == revision[1]))

    try:
        if (not valid() or not _dead(node.get("owner_pid")) or node.get("figure_orphan_recovery")
                or node.get("error") != _ORPHAN or node.get("tool_returned") is not False
                or node.get("job_ids") or node.get("dispatch_phase") != "entered_tool"):
            return None
        if revision is not None:
            return _recover(runtime, step, node["token"], previous_goal, valid, commit=True, revision=revision)
        args = runtime, step, node["token"], goal, valid
        if _recover(*args, commit=False):
            return _recover(*args, commit=True)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    return None
