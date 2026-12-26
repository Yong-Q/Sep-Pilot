# Ethylene and ethane inverse design

Use `ml_membrane_design` to explore the catalog and `ml_membrane_surrogate` to score a design. The inverse-design worker reads a two-gas COF campaign, explores editable seeds, and builds candidate structures with PORMAKE. Run each request in a fresh directory. Every exported candidate includes a CIF, its SHA-256 digest and a construction receipt for the [frozen surrogate](membrane-surrogate.md).

## Site configuration

Use absolute paths from a trusted site installation. The campaign contains pinned references to its molecular grammars, topology registry, seed structures, force-field recipe and baseline scores. Keep the original path bindings accessible to the worker.

```json
{
  "python": "/opt/envs/deep_dreaming/bin/python",
  "archive_dir": "/opt/cof/inverse_design_local/inverse_design/results/cof_selectivity_full_4000_20261203_v2",
  "project_root": "/opt/cof/inverse_design_local",
  "fw_prefix": "/opt/cof/diffusion/inverse_design/results/dreaming_prefix_20261023_v1"
}
```

Archive screening uses Python's standard library. Inventory and assembly require the original graph environment with RDKit, Group SELFIES, ASE and PORMAKE. Frank–Wolfe additionally uses PyTorch, NumPy and the frozen fields referenced by the prefix manifest. Use one CPU thread per library. A single CPU suffices for assembly. Allocate the resources described in the surrogate guide for subsequent scoring.

## Three example requests

1. Discover seeds whose linkers contain a replaceable trifluoromethyl group. Omit `frank_wolfe` for inventory order. Omit `edit` to consider all supported substitutions.

```json
{"list_seeds": true, "frank_wolfe": true, "edit": "CF3_to_CH3", "top_k": 3}
```

The optional optimizer loads both frozen diffusivity fields and uses training-fold scaling on the pinned 128-feature recipe catalog. It runs 64 Frank–Wolfe steps on the eligible named recipes, using the two predicted log diffusivities' difference with twice the ethylene shortfall below the campaign floor subtracted. It resolves the relaxed recipes to existing seeds. The returned acquisition values quantify a search objective. Eligibility depends on editable chemistry and exact catalog membership. The default inventory also includes previously generated seeds. The optimizer uses the eligible seeds across all configured shards, so the selected roster can differ from the historical single-shard run.

2. Pass the inventory's `membrane_result.json` as `input_path`, supply an `edit`, and choose a one-based `seed_rank`. Alternatively, use an inventory entry's `name` as the seed. The following example generates the methyl linker illustrated in the design figure.

```json
{"seed": "tfz+C39+C31+L43_CF3", "edit": "CF3_to_CH3", "top_k": 1}
```

To process consecutive entries in a single job, supply `seed_count` from 1 to 10. Set `top_k` per seed, with at most four products per seed and 20 attempts in total. Use an inventory filtered by the same edit. For example, given ten eligible entries, the following request attempts one product per seed.

```json
{"input_path": "/job/inventory/membrane_result.json", "edit": "CF3_to_CH3", "seed_rank": 1, "seed_count": 10, "top_k": 1}
```

Fresh edits export a digest-verified copy of each original seed CIF under `seed_references`, including seeds with rejected products. Set `include_seed` to false to omit these copies. Each child's `root` matches its reference's `name`. Use matching parent and child inputs under the same [Uni-MOF model](unimof.md) when comparing uptake. Archived seed metrics and Uni-MOF estimates belong to distinct predictors. Missing or changed source CIFs raise an explicit error.

The supervisor receives per-seed proposal failures, assembly rejections and duplicate structure reasons in `failures`. A failed proposal consumes no assembly attempt. Equal CIF digests retain their first successful lineage. Other candidates proceed to inference with their individual seed metrics and campaign floors. The screening summary retains qualified names, failed criteria and matching native reviews even when a preview shows only a few structures.

`CF3_to_CH3` removes three fluorines on one terminal carbon. `remove_F` removes one. Other edits are `add_F`, `C_to_N`, `N_to_C`, `O_to_S` and `S_to_O`. Attachment markers in linker SMILES are represented by `[Fr]`. A chemically possible edit can still fail exact encoding or assembly. The worker reports empty candidate sets and construction failures. A successful assembly can reproduce a known structure.

In a workflow, pass the edit's `membrane_result.json` as `input_path` to `ml_membrane_surrogate`. The agent stages each candidate's `cif_path` and `construction_path` for the surrogate. The worker helper `screen_fresh(design_result, prediction_rows, thresholds, seed_rows=...)` joins the predictions by exact CIF digest and applies the same gates as archive screening. By default both models rescore the original parent CIF in the same job as its edits. The graph surrogate compares each candidate with that parent. Disabling parent export with `include_seed=false` uses the archive baseline for graph screening and removes paired Uni-MOF retention. The field `reference_basis` distinguishes the two cases. Every candidate must have one prediction row. Unscorable rows and rejected criteria appear in the rejection list.

3. Screen all archived edits. Use an optional `seed` to restrict the search to its descendants. Set `rebuild` to true to replay the selected construction requests and require the original scored CIF digest.

```json
{"top_k": 3, "min_adsorption_ratio": 1.25, "min_diffusion_ratio": 1.30, "min_retention": 0.80}
```

The example gives the default thresholds. Both C₂H₄/C₂H₆ ratios must also equal or exceed the seed's ratios. Ethylene uptake in mol/L and diffusivity in m²/s each need to retain the specified fraction of the original seed value and pass the campaign's absolute floors. The worker converts log₁₀ diffusivities to linear units before computing ratios and retention. It prioritizes smaller weighted log losses in uptake and diffusivity with weights 2/3 and 1/3, then larger uptake and diffusivity ratios. The archive returns at most 20 structures.

These are screening estimates. The historical uptake model declares 298 K with unresolved pressure and force field. Matched-loading, mixture and membrane selectivity claims need independent validation. Large diffusivity ratios can arise from very small ethane predictions. Inspect both component values before prioritizing a physical calculation.


When an archived physical review covers the exact candidate name and CIF digest, the worker includes `archived_native_review`. For the illustrated methyl example the original String review marked diffusion provisional because some paths encountered extreme repulsion and a saddle cap. The pair failed its native diffusion gate. Its surrogate screen can still pass. Keep both findings in reports.

## Reproducing the site check

Set `MEMBRANE_INVERSE_CONFIG` to a JSON file with the worker configuration above. Run `python -m pytest tests/test_membrane_inverse.py` inside a CPU allocation after loading the site's graph runtime libraries. The optional integration test exercises the illustrated campaign, checks inclusion in the live Frank–Wolfe inventory, rebuilds the linker and compares the CIF against the archived digest. Unit tests use synthetic fixtures and require no checkpoints.
