"""Source-bound report views of Sep-Pilot membrane receipts.

The plot sandbox consumes the complete JSON. These report tables flatten only
named model outputs and leave the original document available for fact blocks.
"""
from pathlib import Path

from .membrane import ADAPTERS, DESIGN, RESULT, SURROGATE, UNIMOF


def sealed_result(root, node):
    """Use the verified result only, excluding request files and assembly scratch."""
    facts = node["validation_dossier"]["method_facts"]["membrane_native"]
    path = Path(facts["root"]) / RESULT
    matches = [item for item in facts["sources"] if root / item["path"] == path]
    if len(matches) != 1:
        raise ValueError("Missing verified membrane result")
    return str(path), matches[0]["sha256"]


def _pointer(key):
    return key.replace("~", "~0").replace("/", "~1")


def _values(record):
    fields = ("name", "role", "parent_name", "root", "parent", "operator", "source_seed",
              "status", "q_C2H4", "q_C2H6", "q4", "q6", "adsorption_ratio", "D4_m2_s",
              "D6_m2_s", "diffusion_ratio", "q4_retention", "D4_retention", "capacity_loss",
              "acquisition", "fallback", "reason", "rejection_reason",
              "min_effective_adsorption_ratio", "min_effective_diffusion_ratio")
    values = {key: record[key] for key in fields if key in record}
    for key in ("edits", "linker_smiles", "reasons"):
        value = record.get(key)
        if value:
            values[key] = ", ".join(value) if isinstance(value, list) else value
    return values


def _review(row, review):
    row["native_quality"] = review["quality"]
    row["native_pair_diffusion_gate"] = review["pair_diffusion_gate"]
    row["native_pair_joint_validated"] = review["pair_joint_validated"]
    row["native_warnings"] = ", ".join(review["warnings"])


def _unit_map(result):
    units = dict(q4="mol/L", q6="mol/L", q_C2H4="mol/L", q_C2H6="mol/L",
                 D4_m2_s="m²/s", D6_m2_s="m²/s", adsorption_ratio="dimensionless",
                 diffusion_ratio="dimensionless", q4_retention="dimensionless",
                 D4_retention="dimensionless", capacity_loss="dimensionless")
    for gas in ("C2H4", "C2H6"):
        for suffix in ("", "_a", "_b", "_c"):
            units[f"logD_{gas}{suffix}"] = result.get("logD_unit", "log10(D / (m²/s))")
    return {**units, **result.get("units", {})}


def _rows(result, key):
    screening = result.get("screening", {})
    passes = {row["cif_sha256"]: (i, row) for i, row in enumerate(screening.get("candidates", []))}
    rejects = {row["cif_sha256"]: (i, row) for i, row in enumerate(screening.get("rejected", []))}
    for index, record in enumerate(result.get(key, [])):
        source = dict(pointer=f"/result/{key}/{index}")
        row = _values(record)
        if key in ("seeds", "seed_references", "seed_rows"):
            row["role"] = "seed"
        elif key == "candidates" or record.get("parent_name"):
            row.setdefault("role", "candidate")
        if key == "seed_references":
            if "seed_metrics_by_name" in result:
                row.update(_values(result["seed_metrics_by_name"][row["name"]]))
                source["metrics"] = "/result/seed_metrics_by_name/" + _pointer(row["name"])
            elif "seed_metrics" in result:
                row.update(_values(result["seed_metrics"]))
                source["metrics"] = "/result/seed_metrics"
        if "predicted_logD" in record:
            for i, gas in enumerate(result["gases"]):
                row[f"logD_{gas}"] = record["predicted_logD"][i]
                if "predicted_direction_logD" in record:
                    for j, direction in enumerate(result["directions"]):
                        row[f"logD_{gas}_{direction}"] = record["predicted_direction_logD"][i][j]
        digest = record.get("cif_sha256")
        if digest in passes:
            i, accepted = passes[digest]
            source["screening"] = f"/result/screening/candidates/{i}"
            row["screening"] = "qualified"
            for field in ("q4_retention", "D4_retention", "capacity_loss"):
                if field in accepted:
                    row[field] = accepted[field]
        elif digest in rejects:
            i, rejected = rejects[digest]
            source["screening"] = f"/result/screening/rejected/{i}"
            row["screening"] = "rejected"
            row["reasons"] = ", ".join(rejected["reasons"])
        review = record.get("archived_native_review")
        if review:
            source["review"] = source["pointer"] + "/archived_native_review"
        elif record.get("name") in screening.get("native_reviews", {}):
            review = screening["native_reviews"][record["name"]]
            source["review"] = "/result/screening/native_reviews/" + _pointer(record["name"])
        if review:
            _review(row, review)
        yield row, source


def attach(document, summary, tables, *, owner, for_report):
    payload = document["untrusted_content"]
    if not isinstance(payload, dict) or payload.get("tool") not in ADAPTERS:
        if summary["tool"] in ADAPTERS:
            raise ValueError("Missing membrane report envelope")
        return
    tool = payload["tool"]
    if (payload.get("schema_version") != 1 or payload.get("owner") != owner
            or payload.get("physical_validation") is not False):
        raise ValueError("Invalid membrane report source")
    if summary["tool"] in ADAPTERS and (
            tool != summary["tool"] or payload.get("attempt_id") != summary["attempt_id"]
            or [payload.get("job_id")] != list(map(str, summary["job_ids"]))):
        raise ValueError("Membrane report source does not match the verified attempt")
    result = payload["result"]
    keys = {DESIGN: ("seeds", "seed_references", "candidates", "failures"),
            SURROGATE: ("rows", "seed_rows"), UNIMOF: ("predictions",)}[tool]
    units = _unit_map(result)
    hints = dict(tool=tool, physical_validation=False, units=units,
                 row_pointers=["/result/" + key for key in keys if result.get(key)],
                 gas_order=result.get("gases"), direction_order=result.get("directions"))
    # Explicitly distinguish an archived field from evidence available for
    # recomputing that field. Parent names alone supply no numeric baseline.
    if tool == DESIGN and result.get("mode") in {"archive_screen", "archive_rebuild"}:
        hints["retention_basis"] = {
            "kind": "reported_archive_fields", "fields": ["q4_retention", "D4_retention"],
            "scope": "Label as archive-reported retention. Parent identity does not establish "
                     "matched model, pressure, loading or diffusion conditions. Do not extend "
                     "another source's conditions or parent baseline to these values."}
    elif tool == UNIMOF:
        rows = result.get("predictions", [])
        parents = {row.get("name") for row in rows if row.get("role") == "seed" and row.get("name")}
        hints["retention_basis"] = {
            "kind": "within_source_only",
            "paired_rows": [i for i, row in enumerate(rows) if row.get("parent_name") in parents],
            "scope": "Only derive retention for paired rows with a valid positive parent prediction "
                     "from this source. Otherwise omit it or mark unavailable. Never use archived "
                     "parent metrics for a fresh model prediction."}
    document["format_hints"] = hints
    if not for_report:
        return
    for key in keys:
        records = list(_rows(result, key))
        if not records:
            continue
        prior = next((t for t in tables if t.get("sha256") == document["sha256"]
                      and t.get("membrane_section") == key), None)
        if prior:
            if summary["id"] not in prior["source_ids"]:
                prior["source_ids"].append(summary["id"])
            continue
        columns = list(dict.fromkeys(field for row, _ in records for field in row))
        rows = [{field: row.get(field) for field in columns} for row, _ in records]
        tables.append(dict(
            id="T" + str(len(tables) + 1), source_id=summary["id"], source_ids=[summary["id"]],
            path=document["path"], sha256=document["sha256"], document_id=document["id"],
            format="native_membrane_json", membrane_section=key, complete=True,
            columns=columns, rows=rows, row_count=len(rows),
            row_sources=[source for _, source in records],
            row_identity_columns=[c for c in ("name", "role", "root") if c in columns],
            units="See model-specific column units",
            column_units={c: units[c] for c in columns if c in units},
            native_context=dict(tool=tool, physical_validation=False, model=result.get("model"),
                                conditions=result.get("conditions"), section=key)))
