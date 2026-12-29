"""Bounded, read-only comparison of measurements already aligned in an owned CSV."""
import csv
import io
import math
from collections import defaultdict

from .ml_dataset import read_owned


_COLUMN = {"type": "string", "minLength": 1, "maxLength": 128}
SCHEMA = {
    "description": "Analyst DAG node, expected_outputs=[] (receipt only). Compare two columns of an aligned session CSV. Give unique key columns "
                   "(material, gas and varying conditions), declared identical units and optional group_by "
                   "within keys. Returns paired coverage, signed prediction minus reference bias, MAE, RMSE, "
                   "worst keys and source hash. Inspect method and condition compatibility separately. "
                   "For separate files first join by identity in run_analysis_sandbox, never by row order.",
    "schema": {"type": "object", "additionalProperties": False,
               "required": ["data_csv", "keys", "prediction", "reference", "prediction_unit", "reference_unit"],
               "properties": {"data_csv": {"type": "string", "minLength": 1},
                              "keys": {"type": "array", "items": _COLUMN, "minItems": 1,
                                       "maxItems": 12, "uniqueItems": True},
                              **{k: _COLUMN for k in ("prediction", "reference", "prediction_unit",
                                                      "reference_unit", "group_by")}}}}


def _metrics(rows):
    paired = [(key, delta) for key, delta in rows if delta is not None]
    result = dict(total=len(rows), paired=len(paired), missing=len(rows)-len(paired))
    if not paired:
        return dict(result, mae=None, rmse=None, bias=None, worst_key=None)
    worst, peak = max(paired, key=lambda pair: abs(pair[1]))
    scale = abs(peak) or 1.
    normalized = [d / scale for _, d in paired]
    n = len(normalized)
    return dict(result, mae=scale * (math.fsum(map(abs, normalized))/n),
                rmse=scale * math.sqrt(math.fsum(x*x for x in normalized)/n),
                bias=scale * (math.fsum(normalized)/n), worst_key=worst, worst_delta=peak)


def compare(root, data_csv, keys, prediction, reference, prediction_unit, reference_unit, group_by=None):
    if not prediction_unit.strip() or prediction_unit.strip() != reference_unit.strip():
        raise ValueError("Align units and measurement basis before comparison")
    columns = [*keys, prediction, reference]
    if not keys or len(set(columns)) != len(columns) or (group_by is not None and group_by not in keys):
        raise ValueError("Use distinct value and identity columns and group only by an identity column")
    raw, source = read_owned(root, data_csv)
    table = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    header = next(table, [])
    if len(set(header)) != len(header) or not set(columns).issubset(header):
        raise ValueError("Check CSV headers for missing or duplicate names")
    indices = [header.index(c) for c in columns]
    seen, rows, groups = set(), [], defaultdict(list)
    for line, row in enumerate(table, 2):
        if not row:
            continue
        if len(row) != len(header) or len(rows) >= 50000:
            raise ValueError(f"Check CSV width or split into at most 50000 rows at record {line}")
        *identity, left, right = [row[i].strip() for i in indices]
        key = tuple(identity)
        if not all(key) or any(len(v) > 128 for v in key) or key in seen:
            raise ValueError(f"Missing, oversized or duplicate identity at record {line}. Include varying conditions in keys")
        seen.add(key)
        values = [None if v.lower() in {"", "na", "n/a", "null"} else float(v) for v in (left, right)]
        delta = None if None in values else values[0] - values[1]
        if any(not math.isfinite(v) for v in [*values, delta] if v is not None):
            raise ValueError(f"Nonfinite number at record {line}")
        rows.append((key, delta))
        if group_by is not None:
            groups[key[keys.index(group_by)]].append(rows[-1])
            if len(groups) > 64:
                raise ValueError("Use a grouping column with at most 64 distinct values")
    metrics = _metrics(rows)
    if not metrics["paired"]:
        raise ValueError("No complete measurement pair. Inspect missing values and the upstream join")
    return dict(ok=True, read_only=True, source=source, keys=keys, prediction=prediction, reference=reference,
                declared_unit=prediction_unit.strip(), overall=metrics, group_by=group_by,
                groups=[dict(group=k, **_metrics(v)) for k, v in groups.items()],
                scope="Prediction minus reference on complete CSV pairs only. Conditions, units, "
                      "convergence and upstream join completeness are not independently verified.")


def execute(params):
    from .workspace import session_root
    from .watch_context import get_context
    context = get_context()
    if not context.get('username') or not context.get('conv_id'):
        raise PermissionError("Paired comparison requires an owned conversation")
    return compare(session_root(), **params)
