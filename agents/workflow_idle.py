"""Negative lifecycle polling cache for an already swept, completed graph.

Only a native dispatcher can populate the hint. It never authorizes a claim,
changes a node, acknowledges an event or supplies state to a user request.
"""
import hashlib
import json
import os
from pathlib import Path
import stat
import time

from .workflow_snapshot_cache import _identity

FULL_SWEEP_SECONDS = 180


def _file(path, *, optional=False):
    path = Path(path)
    try:
        info = path.stat(follow_symlinks=False)
    except FileNotFoundError:
        if optional:
            return str(path), None
        raise
    if not stat.S_ISREG(info.st_mode):
        raise ValueError('unexpected lifecycle source')
    return str(path), _identity(info)


def _signature(conv, runtime, store, watch):
    """Identify every durable dispatcher input and the current user controls."""
    from .job_watch import LEGACY_WATCH_FILE, WATCH_FILE
    from .task_line import LEGACY_LINE_FILE, LINE_FILE

    session = conv.session
    if (runtime is None or runtime.main is not session or runtime.lifecycle is not store
            or runtime.job_watch is not watch or session._lifecycle_store is not store
            or (runtime.username, runtime.conv_id) != (conv.username, conv.conv_id)
            or conv.is_processing or conv.interrupt_requested or conv.interrupt_message
            or session._interrupt_requested() or session.task_complete is not True
            or session._awaiting_plan_approval or session._pending_workflow_patch
            or session._pending_user_interaction or session._pending_param_question
            or session._waiting_for_user_input or session._pending_handoff or runtime.futures):
        return None
    goal = session.goal_contract
    if not goal.execution_authorized or not goal.approved_plan_version:
        return None
    claims = getattr(store, '_active_claim_cache', None)
    mailbox = store._file_identity()
    if mailbox is None or not claims or claims != (mailbox, ()):
        return None
    watch_path = watch._watch_file
    lines_path = runtime.task_lines._file
    files = [
        _file(runtime.root / 'session_checkpoint.json'),
        _file(runtime.root / 'recovery_state.json', optional=True),
        _file(watch_path, optional=True),
        _file(lines_path),
    ]
    if watch_path == WATCH_FILE:
        files.append(_file(LEGACY_WATCH_FILE, optional=True))
    if lines_path == LINE_FILE and not os.environ.get('BIMEM_TASK_LINE_FILE'):
        files.append(_file(LEGACY_LINE_FILE, optional=True))
    goal_hash = hashlib.sha256(json.dumps(goal.to_dict(), sort_keys=True, allow_nan=False).encode()).digest()
    return (os.getpid(), conv.username, conv.conv_id, conv.current_uid,
            getattr(conv, '_workflow_user_control_epoch', 0), session._current_line_id,
            id(session), id(runtime), id(store), id(watch), id(session._runtime_snapshot),
            goal_hash, mailbox, tuple(files), _file(runtime.store.path))


def signature(conv, runtime, store, watch):
    try:
        return _signature(conv, runtime, store, watch)
    except (AttributeError, OSError, TypeError, ValueError, RuntimeError):
        return None


def can_skip(conv, runtime, store, watch, before):
    """Check pending mail even on a hit and reject changes during that read."""
    cached = getattr(runtime, '_idle_sweep', None)
    if (not before or not cached or cached[0] != before
            or not 0 <= time.monotonic() - cached[1] < FULL_SWEEP_SECONDS):
        return False
    return not store.pending() and signature(conv, runtime, store, watch) == before


def remember(conv, runtime, store, watch, before, state, jobs):
    """Require a complete stable sweep before skipping any subsequent tick."""
    if (not before or runtime.main is not conv.session or state.get('status') != 'completed' or not state.get('nodes')
            or (state.get('username'), state.get('conv_id')) != (conv.username, conv.conv_id)
            or state.get('plan_version') != conv.session.goal_contract.approved_plan_version
            or state.get('goal_contract', {}).get('version') != conv.session.goal_contract.version
            or state.get('user_paused') or state.get('branch_blockers')
            or state.get('pause_kind') or (state.get('failure_recovery') or {}).get('incidents')
            or any(node.get('status') != 'succeeded' or node.get('phase') != 'finish'
                   for node in state['nodes'].values())
            or any(event.get('sent') is not True for event in state.get('outbox', {}).values())
            or any(record.get('phase') not in {'accepted', 'recovered_external_finish'} or record.get('lease')
                   for record in (state.get('scientific_owner_reviews') or {}).values())
            or any(job.get('terminal') is not True or job.get('pending_notification')
                   or str(job.get('state') or '').upper() in {'', 'UNKNOWN', 'UNCONFIRMED'} for job in jobs)):
        return
    if jobs and not Path(watch._watch_file).is_file():
        return
    registered = {str(job.get('job_id')) for job in jobs if job.get('state') == 'COMPLETED'
                  and not job.get('failed')}
    if any(str(job_id) not in registered for node in state['nodes'].values()
           for job_id in node.get('job_ids', [])):
        return
    if signature(conv, runtime, store, watch) == before:
        runtime._idle_sweep = (before, time.monotonic())
