# COF membrane design with site-trained models

The optional C₂ workflow uses an existing COF campaign and its trained checkpoints. Install the campaign and its original environments on storage shared with the Slurm workers. The repository includes the adapters. The site supplies the models, structures and training code.

## Configure a site

Merge the following section into the runtime JSON selected by `BIMEM_RUNTIME_CONFIG` or the local `config/runtime.json`. Replace the example absolute paths with site paths. Use the same campaign for both design and transport. The campaign references its original pinned assets by path.

```json
{
  "membrane": {
    "inverse": {
      "python": "/opt/envs/deep_dreaming/bin/python",
      "project_root": "/opt/cof/inverse_design_local",
      "archive_dir": "/opt/cof/inverse_design_local/inverse_design/results/cof_selectivity_full_4000_20261203_v2",
      "fw_prefix": "/opt/cof/diffusion/inverse_design/results/dreaming_prefix_20261023_v1",
      "runtime_script": "/opt/cof/inverse_design_local/slurm/joint_synergy_runtime.sh"
    },
    "surrogate": {
      "python": "/opt/envs/deep_dreaming/bin/python",
      "project_root": "/opt/cof/inverse_design_local",
      "campaign": "/opt/cof/inverse_design_local/inverse_design/results/cof_selectivity_full_4000_20261203_v2/gpu/campaign.json",
      "transport_python": "/opt/envs/transport/bin/python",
      "runtime_script": "/opt/cof/inverse_design_local/slurm/joint_synergy_runtime.sh",
      "workers": 2,
      "device": "cpu"
    },
    "unimof": {
      "python": "/opt/envs/Uni-Core/bin/python",
      "root": "/opt/models/Uni-MOF",
      "device": "cpu"
    }
  }
}
```

The optional `runtime_script` is a trusted site bootstrap for shared libraries. The `fw_prefix` is needed for Frank–Wolfe optimization. Each adapter runs under its own Python executable. The web process stays independent of PyTorch, Uni-Core and the graph libraries.

## From a question to a decision

```mermaid
flowchart TD
    Q[Research question] --> P[Coordinator and approved DAG]
    P --> S[Editable seed inventory and optional Frank–Wolfe]
    S --> E[Linker edit and PORMAKE assembly]
    P --> A[Archive screen or exact replay]
    E --> C[Verified CIFs and construction records]
    A --> C
    C --> G[Graph uptake and directional diffusion]
    C --> U[Uni-MOF mixture uptake]
    G --> R[Check component values, retention and screening gates]
    U --> R
    R --> D[Answer or requested figure and report]
    E -. failed attempt .-> F[Supervisor and repair planner]
    G -. failed attempt .-> F
    U -. failed attempt .-> F
    F -. evidence and proposed correction .-> P
```

Use the read-only `lookup_membrane_seed` tool to check a recipe name against the campaign manifest. It returns exact membership and up to five close matches. Only the requested seed is eligible for dispatch.

Each compute node uses a fresh session directory and publishes `membrane_result.json`. The coordinator can bind `input_path` to output index zero of the upstream node. The model worker receives snapshots of the selected structures and verifies their hashes. The two prediction branches can read the same input concurrently. A standalone CIF supports Uni-MOF uptake and transport predictions. Graph uptake additionally requires the construction record.

| Tool | Supported input | What the result establishes |
| --- | --- | --- |
| `ml_membrane_design` | Archive thresholds, editable seed inventory, or seed and edit | Archived prediction ranking, reproduced structure identity or newly assembled structures |
| `ml_membrane_surrogate` | CIF or design receipt | Diffusivity by direction and gas, graph uptake when available, and gates for fresh edits |
| `ml_unimof_predict` | CIF or design receipt | Predicted uptake in mol/L at 298 K, nominal 1 bar and equimolar feed |

The graph and Uni-MOF models use different label sources. Keep their component values and rankings separate. Evaluate ethylene retention against the corresponding parent within each model. The ratio floor for each property is the larger of its requested minimum and the parent ratio. Absolute ethylene floors also apply. A failed assembly, an unscorable graph, a rejected candidate and a failed Slurm job each have a different meaning. Only a failed execution calls for technical recovery.

If the models disagree, retain both predictions and inspect the conditions, component magnitudes and archived physical review. Verification under matched loading and pressure remains a separate scientific task. See the [campaign settings](membrane-inverse.md), [transport model](membrane-surrogate.md) and [Uni-MOF checkpoint](unimof.md).
