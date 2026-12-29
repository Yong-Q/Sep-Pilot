"""Short-lived MD interface observations for tie-breaking on a single backend."""
import time
from collections import OrderedDict
from threading import Lock

_samples = OrderedDict()
_lock = Lock()
_TTL = 1800


def record(root, placement, durations, *, now=None):
    """Consume an already bound, successful MD run. Re-review never refreshes it."""
    if not isinstance(durations, dict):
        return
    elapsed = durations.get('interface')
    if type(elapsed) not in (float, int) or not 0 <= elapsed <= 86400:
        return
    key = (str(root), placement['reported_node'], placement['job_id'])
    with _lock:
        _samples.setdefault(key, (time.monotonic() if now is None else now, elapsed))
        while len(_samples) > 512:
            _samples.popitem(last=False)


def slow_nodes(root, *, now=None):
    """Two recent slow starts on this installation are required for a soft penalty."""
    now = time.monotonic() if now is None else now
    by_name = {}
    with _lock:
        for (scope, node, _), (stamp, elapsed) in reversed(_samples.items()):
            if scope == str(root) and 0 <= now - stamp <= _TTL:
                recent = by_name.setdefault(node, [])
                if len(recent) < 2:
                    recent.append(elapsed)
    return sorted(n for n, values in by_name.items() if len(values) == 2 and min(values) >= 60)


def penalty(snapshot, tool, name):
    return tool == 'run_md_optimize' and name in snapshot.get('slow_md_interfaces', ())
