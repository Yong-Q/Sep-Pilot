"""Read small delivered SQLite tables solely inside an isolated offline data worker."""

from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
import uuid


# The database is an opaque bound byte string for the host. Never import the
# delivered script or open an untrusted SQLite schema on the application host.
_READER = """
import base64, json, math, re, sqlite3
from pathlib import Path
p = Path('/tmp/evidence.sqlite')
p.write_bytes(base64.b64decode(BLOB,validate=True))
db = sqlite3.connect('file:/tmp/evidence.sqlite?immutable=1&mode=ro',uri=True)
db.execute('PRAGMA query_only=ON')
db.execute('PRAGMA trusted_schema=OFF')
db.execute('PRAGMA temp_store=MEMORY')
ticks = iter(range(2000))
db.set_progress_handler(lambda: int(next(ticks, None) is None), 500)
check = list(db.execute("PRAGMA integrity_check(1)"))
if check != [('ok',)]:
    raise ValueError('integrity check did not pass')
db.set_authorizer(lambda op,*args: sqlite3.SQLITE_OK if op in (sqlite3.SQLITE_READ,sqlite3.SQLITE_SELECT) else sqlite3.SQLITE_DENY)
tables = list(db.execute("SELECT name,sql FROM sqlite_master WHERE type='table' LIMIT 9"))
if not 1 <= len(tables) <= 8:
    raise ValueError('table bound')
observed=[]
for name,sql in tables:
    if not re.fullmatch('[a-zA-Z_][a-zA-Z0-9_]{0,63}',name) or not sql.lstrip().upper().startswith('CREATE TABLE '):
        raise ValueError('ordinary tables only')
    if name.startswith('sqlite_'):
        continue
    cursor = db.execute('SELECT * FROM "'+name+'" LIMIT 17')
    fields = [x[0] for x in cursor.description]
    if len(fields)>48 or any(not re.fullmatch('[a-zA-Z_][a-zA-Z0-9_]{0,63}',f) for f in fields):
        raise ValueError('invalid columns')
    def bounded(value):
        if value is None or isinstance(value,int) or isinstance(value,float) and math.isfinite(value):
            return value
        if isinstance(value,str) and len(value)<=80 and re.fullmatch('[A-Za-z0-9_.+ -]*', value):
            return value
        return {'nonempty':bool(value),'omitted':True}
    rows = [[bounded(v) for v in row] for row in cursor]
    observed.append(dict(table=name, columns=fields, rows=rows[:16], truncated=len(rows)>16))
db.close()
raw = json.dumps(observed, allow_nan=False)
if len(raw)>12000:
    raise ValueError('preview bound')
Path('/output/tables.json').write_text(raw)
"""


def sqlite_observation(root, source):
    """Only inspect already attested output paths, never accept a database as instructions."""
    from .plot_sandbox import _read, plot_result_code
    from .sandbox_recipe import _PRIVATE

    if not (os.environ.get("BIMEM_SANDBOX_ALLOW_LOCAL") == "1" or os.environ.get("SLURM_JOB_ID")):
        return None
    try:
        (db,) = [
            a
            for a in source["artifact_observations"]
            if Path(a["path"]).suffix.lower() in (".sqlite", ".sqlite3", ".db")
        ]
        raw = _read(root, Path(db["path"]), 44 * 1024)
        if not raw.startswith(b"SQLite format 3\x00") or hashlib.sha256(raw).hexdigest() != db["sha256"]:
            return None
        anchor = next(i for i in source["input_sources"] if i["path"].lower().endswith(".csv"))
        directory = root / "evidence" / ("sqlite-review-" + uuid.uuid4().hex)
        result = plot_result_code(
            "BLOB = " + repr(base64.b64encode(raw)) + "\n" + _READER,
            input_files=[
                dict(
                    path=anchor["path"], input_id="source", format="csv", expected_sha256=anchor["sha256"]
                )
            ],
            output_dir=str(directory),
            owned_root=root,
            timeout_seconds=6,
            _mode="data",
            _owner=dict(username=root.parent.name, conv_id=root.name),
            _declared_outputs=[dict(name="tables.json", format="json")],
        )
        if (
            not result.get("ok")
            or result["exit_code"] != 0
            or result["sandbox"]["os_isolated"] is not True
            or result["sandbox"]["network"] is not False
        ):
            return None
        (artifact,) = result["artifacts"]
        summary = _read(root, Path(artifact["path"]), 12000)
        if hashlib.sha256(summary).hexdigest() != artifact["sha256"] or _PRIVATE.search(summary.decode()):
            return None
        receipt = directory / "execution.json"
        return dict(
            database_sha256=db["sha256"],
            integrity_check="ok",
            untrusted_tables=json.loads(summary),
            trusted_instructions=False,
            scope="Bounded offline SELECT of ordinary tables. Long and binary cells are omitted.",
            output=dict(path=artifact["path"], sha256=artifact["sha256"]),
            receipt=dict(
                path=str(receipt), sha256=hashlib.sha256(_read(root, receipt, 1024**2)).hexdigest()
            ),
        )
    except (ValueError, OSError, KeyError, TypeError, StopIteration, SyntaxError, RuntimeError):
        return None
