# Frozen COF adsorption and transport screening

Use the surrogate on a realized COF to estimate C₂H₄ and C₂H₆ transport. Pass a PORMAKE construction receipt as well to predict adsorption from the corresponding seed and linker graph. For adsorption from a standalone CIF, use the separate [Uni-MOF adapter](unimof.md).

The site installation provides the inverse-design source tree, its pinned catalog and checkpoint files, a campaign JSON containing the frozen force-field recipe, and the two original Python environments. Run the adapter in a fresh process with the adsorption environment. Set the worker's library paths as required by the site's joint runtime. The adapter invokes the transport Python separately. No model is loaded by the web server.

Example worker configuration with placeholder site paths:

```json
{
  "project_root": "/opt/cof/inverse_design_local",
  "campaign": "/opt/cof/inverse_design_local/inverse_design/results/run/gpu/campaign.json",
  "transport_python": "/opt/envs/LiIonMl/bin/python",
  "workers": 2,
  "device": "cpu"
}
```

Use the original site's path bindings for external model files. The runtime verifies the adsorption model, transport checkpoint, feature cache and recipe identities. Use a scheduled CPU allocation with at least three CPUs. The feature builder reserves two CPUs and caps parallelism to the remaining allocation. Four CPUs support two concurrent feature workers. Use one BLAS and OpenMP thread per process.

Example adapter request:

```json
{
  "cif_paths": ["/job/input/candidate.cif"],
  "construction_paths": ["/job/input/construction.json"]
}
```

Each input must match exactly one SHA-256 in its assigned construction receipt. A single shared receipt may cover an entire batch. Multiple receipts follow the input order. Omit receipts for transport alone.

## Reading the output

- The gas order is C₂H₄ then C₂H₆. Each `predicted_direction_logD` row contains the a, b and c values in log₁₀(m²/s). The model uses 64 orientations and 25 topology scales. The scalar log diffusivity corresponds to the mean in linear units. `D4_m2_s` and `D6_m2_s` are the scalar values in linear units.
- `q4` and `q6` are graph-quotient uptake predictions in mol/L. The legacy model declares 298 K and leaves pressure and force field unresolved. The adapter retains the full view-panel evidence and excludes unscorable graphs from joint ranking.
- `adsorption_ratio` and `diffusion_ratio` each divide the ethylene estimate by its ethane counterpart. Use them for screening. Mixture selectivity, matched loading, and native physical verification require independent evidence.
- The output directory contains the adsorption panel audit, transport inputs and prediction receipt. Assign a new directory for each attempt to retain earlier evidence.

## Fresh parent comparisons

For new linker edits, supply the worker with `seed_references`, an array of
objects containing `name`, `cif_path`, and `cif_sha256`. Use a distinct name
for each archived parent. The worker reads the shard bindings from
`prepared.json` two directories above the configured campaign file and verifies
the campaign and baseline hashes. It binds the staged parent CIF to its
original graph by name and digest. An edited parent can have a different
`source_seed` identifying the original node context.

The worker scores parent and child graphs together and computes transport for
their realized structures with the same frozen recipe and checkpoint. The
returned `seed_rows` follow the input reference order. Pair each candidate's
root name with the corresponding seed row for retention calculations. Keep
archived predictions separate from these fresh paired comparisons.
