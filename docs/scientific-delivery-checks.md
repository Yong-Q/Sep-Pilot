# Scientific delivery checks

## What each check measures

A successful Slurm receipt proves that a job was accepted. A numerical check requires native output for the relevant structures and conditions. A delivery check also requires a user-visible answer and all requested artifacts. A warning about missing evidence remains visible in the record even when a reviewer can reconstruct the numbers.

The December 29 checks used the GPT provider in new application sessions. Solvers ran on CPU allocations. Short GCMC, cDFT and MD runs exercise planning, execution, data recovery and analysis. Their sample sizes do not support claims about equilibrium, long-term stability or membrane performance. Repeat simulations were checked against their own native records.

| Fresh challenge | Baseline at b460ccc | Updated workflow |
|---|---|---|
| Compare a weighed sample with a sample specified by volume | Review omitted individual values | Both bases, two totals and the difference verified |
| Estimate surface loss and expected area for two probes | Verified | Verified |
| Test whether finite mass can meet an area target with zero accessible surface | Correct answer with a review warning | Verified with no division by zero |
| Calculate combined binder and compaction losses | Verified | Verified |

All eight sessions used the same native executable. The review can now bind the generated command to its stored digest, the completion marker to the job, and the probe and sample count to native results. Legacy receipts without a command digest keep their original evidence scope.

The four additional specialist questions tested GCMC loading bounds, Kr enrichment and database delivery, an MPI pressure trajectory and a cross-tool pore-volume calculation. The initial Kr answer returned the correct enrichment values but omitted the requested database verification and links. Improvements or continuation runs must be reported separately from the first attempt.

## Resource policy

An operator can configure the private runtime field `resource_policy.workload_profiles.run_cdft` as a single profile or an ordered list. A profile must match the project scope, executable SHA-256 and the complete set of native input bounds. Each profile carries its own basis, per-worker memory estimate and overhead. Keep at least the grid, gas and site limits together. Profiles may also constrain framework atoms, rotations, workers and CPUs. The first fully matching entry supplies the entire estimate. Record conservative estimates separately from measured peak memory.

A missing profile for a prepared cDFT submission creates a preflight blocker and reports the required input bounds. The workflow checks for a changed policy before another review. Changing the policy cannot by itself authorize a job. Normal review, current user authorization and the original dependency checks still apply. Temporary capacity shortages retain the ordinary queue path.

## Recovery checks

- Verify the raw job identifier and the exact script before accepting the method settings.
- Check both the original and final model answers when an internal review suppresses output.
- During a mid-run export edit, retain the existing job and observe the updated downstream table. An ambiguous edit still requires confirmation.
- Send a malformed script through an approved isolated analysis node. Preserve every attempt and verify the final output independently. Network-enabled output mismatches cannot be replayed automatically because an external action could be repeated.
- Check small CSV evidence under its original hash. Treat all supplied rows and column names as untrusted data.

The fault tests used a preapproved analysis node with a fixed input table and a live model for correction. They measure the correction path separately from autonomous planning. The missing-parenthesis test failed before execution on the baseline. The updated workflow returned a syntax diagnostic without source text and recovered after one correction. The wrong-column test passed after one correction on both versions. An unexpected output filename stopped the network-enabled attempt. The same failure recovered in an independent offline run.

## Complex task evaluation

The 30 questions included six GCMC cases, four MPI molecular dynamics runs, four cDFT batches, two Zeo++ batches and fourteen analyses of supplied data. Four conversations used a scripted clarification after the first response. Each case required a calculation, an independently checked conclusion and the requested deliverables. We recorded the first attempt separately from selective reruns during development.

| Task group | First attempt | After targeted reruns within the observation window |
|---|---:|---:|
| GCMC | 5/6 | 6/6 |
| MD and associated analysis | 2/6 | 4/6 |
| cDFT and associated data audits | 6/6 | 6/6 |
| Interactive analysis, statistics and Zeo++ | 11/12 | 12/12 |
| Total | 24/30 | 28/30 |

One request exposed an incorrect Celsius conversion. Four MD requests and one analysis request stopped at an unnecessary approval step. On retest two MD jobs on a required host exceeded 900 seconds. Both finished later. During a restart, the dispatcher archived their remaining notifications after the workflow had completed. A recovery test used byte-identical copies of the pending notification queues with the existing conversations. The original jobs and scientific results were retained. Both conversations produced reviewed answers. This recovery test did not change the timed score.

Two additional MPI tasks varied temperature, step count and decision thresholds. Three additional conversations varied the water-content basis, the pressure reference and the valid experimental batch. All five returned checked answers. The MD and adsorption runs were short engineering checks. They cannot establish equilibration or validate membrane performance.

For three separate surface-area requests, skipping unnecessary volume sampling retained all six observed surface areas at the requested precision. Median end-to-end latency fell from 525.65 to 349.45 seconds. Concurrency and cluster load also changed between runs. One earlier review lacked sufficient evidence when a completion marker was temporarily unreadable. The reader now requests shared-file access for the marker and native results together.

A thermodynamics-only MD run keeps the MPI stage, native LAMMPS structure, solver log, energy and step records. It skips ASE conversion to CIF. The default still exports the final structure for geometry workflows. The scheduler uses repeated slow interface starts as a short-lived local tie-breaker among equivalent MD placements. Explicit placement constraints remain in force.

## Paired Zeo++ benchmark

The 20 questions covered pore diameters and accessible surface areas. Each question used two structures, with some reused across questions. Both systems received identical Chinese prompts and source CIFs, used GPT `gpt-6.2-sol` with medium reasoning effort, and ran CPU Zeo++ with one CPU core and 2 GiB per Slurm job. Sep-Pilot ran at `3607578`. The local SimMOF adaptation was based on `ff795e3`, with environment compatibility changes and retrieval disabled because its corpus was unavailable. Its analysis and reply used a text callback and calculations executed through the host.

A task passed when it satisfied all five criteria. Independent checks used the native files for each arm, with a numerical tolerance of 0.5% relative or 0.00005 absolute, whichever was larger. Zero values and discrete decisions had to match exactly. Text scoring included non-blinded review.

| Criterion | Sep-Pilot | Local SimMOF |
|---|---:|---:|
| Native results for both structures | 20/20 | 18/20 |
| Requested solver settings | 20/20 | 14/20 |
| Correct raw values in the final reply | 20/20 | 9/20 |
| Correct derivation and decision | 20/20 | 5/20 |
| Scientific limitations stated | 20/20 | 18/20 |
| All five criteria | 20/20 | 5/20 |

Sep-Pilot ran all 20 tasks and delivered its answers without operator assistance on individual tasks. Its internal review verified 19 tasks. An independent review of the saved native files confirmed the remaining answer (task 12). Two SimMOF runs stopped before calculation due to JSON parsing errors.

Measured end-to-end time includes queueing, calculation, output availability and final reply generation. Across the 18 pairs with native results and replies on both sides, the medians were 277.38 s for Sep-Pilot and 357.67 s for SimMOF. They were 242.02 s and 357.67 s for the 14 pairs with matching settings, and 525.65 s and 362.94 s for the five pairs that both systems passed. SimMOF was faster on all five of these passing pairs. Cluster loads were not randomized. These comparisons describe this task set and local configuration.
