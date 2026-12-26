# Uni-MOF screening of COF candidates

Use this adapter for the equimolar ethylene/ethane mixture at 298 K and a
nominal total pressure of 1 bar. The model estimates component loadings in
mol/L from the CIF and 39 guest features. The dimensionless adsorption ratio
is ethylene uptake divided by ethane uptake. A high ratio alone provides no
evidence of fast transport or measured membrane selectivity. Verify promising
structures under the requested conditions with a physical calculation.

## Local model installation

Run the adapter in its own Uni-Core Python process. Configure the adapter
with an absolute `root` pointing to the Uni-MOF directory containing
`NEW_Molecule` and set `device` to `cpu` for the Slurm workflow. Use a trusted,
administrator-provisioned tree. This process imports native training code and
loads a PyTorch checkpoint. The API process needs no torch or Uni-Core imports.

Required under `NEW_Molecule/` are the campaign's `unimof/` package,
`c2_transfer.py`, its imports including `physics.py` and `c2_experiment.py`,
and these files under `c2_original_active_20261019/`:

- `runs/40712/checkpoint_best.pt`
- `data/40712/dict.txt`
- `data/40712/manifest.json`

The adapter pins all three SHA-256 digests. It uses the native paired record
builder and dataset transforms in memory, loads model parameters strictly,
and reverses the training log1p normalization. The external training LMDB
files are unnecessary. No training jobs are started.

Pass `{"cif_paths": ["/absolute/path/to/candidate.cif"]}` to the worker.
Each row carries the resolved input path, `q_C2H4`, `q_C2H6` and
`adsorption_ratio`. A finite nonpositive prediction is retained with
a null ratio and a rejection reason. Exclude such rows when ranking.
Use ordered CIFs with symbols in the training vocabulary. Inputs larger than
the checkpoint's atom budget after hydrogen handling raise an error to avoid
randomly changing the structure between gas evaluations.

## Verification and scope

The 40,712-material active-learning checkpoint uses original cDFT mixture
labels. Its archived matched comparison used 6,987 materials repeatedly
during acquisition. Treat those metrics as adaptive evaluation. The campaign
stopped below its full-model parity target. Additional training and acquisition
are separate operations.

For a numerical regression, set `UNIMOF_REFERENCE_ROOT` to the model root,
`UNIMOF_REFERENCE_PYTHON` to the Uni-Core Python executable, and
`UNIMOF_REFERENCE_CIFS` to the directory containing the original
`linker110_C_linker46_C_sod_relaxed.cif` and
`linker110_C_linker53_C_sod_relaxed.cif`. From the project test environment
run `python -m pytest -q tests/test_membrane_unimof.py`. The optional test
starts a separate worker and compares the four component predictions with
`test_results/40712/predictions.csv` at an absolute tolerance of 0.0001 mol/L.
The reference CPU run reproduced all four values within 0.000002 mol/L.
This checks checkpoint and preprocessing fidelity. Predictive accuracy on
new linker edits requires separate validation.
