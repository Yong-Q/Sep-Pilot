<div align="center">

<img src="docs/figures/sep-pilot-logo.png" width="100" alt="Sep-Pilot logo">

# Sep-Pilot

### An intelligent workspace for molecular simulation and materials research

Plan calculations, follow their execution, and organize traceable results from a research question.

**[Features](#features) · [Agent collaboration](#agent-collaboration) · [Quick start](#quick-start) · [Scientific software configuration](#scientific-software-configuration) · [Results and validation](#results-and-validation) · [License](#license)**

</div>

Sep-Pilot brings conversations, task graphs, and computational tools together in one workspace. Researchers can describe a goal, provide structures and parameters, review a plan, and follow jobs. The system coordinates specialist agents according to task dependencies and organizes results, figures, and reports. Available calculations depend on the installed software, resources, and configuration of the deployment environment.

![A membrane screening request beside its proposed task graph](docs/figures/03_platform.png)

*Sep-Pilot workspace concept with illustrative settings and job logs.*

![Sep-Pilot agent collaboration architecture](docs/architecture-overview.png)

The diagram shows the principal roles and data flow. The lifecycle diagram shows how a Slurm node advances from dispatch through monitoring and result verification. [Slurm workflow lifecycle](docs/autonomous-science-validation.md#slurm-workflow-lifecycle)

## Features

- **Planning and visualization**: organize a research objective into a dependency graph and inspect nodes, status, and results in the interface.
- **Scientific workflows**: connect tools for structure and CIF preparation, pore analysis, charge assignment, GCMC, Henry calculations, molecular dynamics, String/TST, classical density functional theory (cDFT), and result analysis.
- **Data and machine learning**: support feature preparation, training, prediction, and active-learning workflows, subject to available data and installed dependencies.
- **Cluster execution and recovery**: connect to Slurm through deployment configuration and track jobs, attempts, resources, and outputs. Independent branches can run concurrently; recovery checks how existing results relate to the current task.
- **Figures, reports, and literature**: produce figures and reports from task results and find and record literature sources. A routine calculation report does not need an unsolicited literature comparison.
- **Task isolation**: organize inputs, workflows, evidence, and artifacts by session. Generated code can run in a sandbox, and its outputs can be used by downstream nodes.

## Agent collaboration

The lead agent turns the research question into a directed acyclic graph (DAG). When it hands a step to a specialist, it saves the receiving role, the user's current conditions and the relevant evidence. A restarted conversation can resume with that specialist. If the user pauses a plan and changes a parameter, workers check the conversation and plan revision before claiming the next step.

Independent nodes can run concurrently. When worker slots are scarce, the scheduler prioritizes ready steps that unblock other work. It reserves a batch of compatible steps in one transaction and checks resource conflicts within the batch. For a Slurm calculation, the executor records the owner, scheduler, job ID and submission script. If the submission response times out, the workflow keeps the attempt open for reconciliation. A dependent reader advances when the job state and its recorded outputs support completion.

The agent that encounters a missing file can consult the task's source index and continue. Repeated failures can reach the supervisor and repair agent, which pass the coordinator a proposed change and the evidence needed to verify it. The operations panel shows which role has received the handoff.

Analysis agents can use native tools or an isolated Python sandbox to process results, render figures and produce a PDF. The [figure style guide](docs/llm-result-plotting.md) explains the shared palette, sizing, editable exports and how to override the defaults. Reports can cite files, links or DOIs consulted during the task. Scientific conclusions still require evidence of convergence, appropriate units and a valid comparison.

For a comparison of model predictions and simulations, ask for errors by gas and a table of matched observations. The analyst can align separate files in the sandbox and pass the CSV to `compare_paired_metrics`. The tool reports missing pairs, bias, MAE and RMSE. The supervisor can inspect the source table and the calculation receipt. Matching declared units alone cannot establish that temperatures, pressures or measurement bases agree.

### How agents choose skills

The planner selects up to four short guides for the current question. The read-only `discover_skills` tool also accepts a skill ID, a tool name or a short description. An empty query lists the catalog. The planner checks registered tools and their owners before drafting a workflow. A skill match alone cannot authorize execution or confirm that a scientific package is installed.

For example, ask “Which tools would you use for pore geometry, equilibrium adsorption and transport barriers? Check the workflow without submitting jobs.” For a calculation, specify the materials, scientific conditions and deliverables. The agent can use separate branches for independent analyses and carry forward verified results after an edit.

When a native tool lacks a transformation, the agent can write and correct a Python script in the sandbox. After a verified delivery, eligible offline scripts become discoverable in new conversations under the same account and model connection. The planner sees brief method hints and can inspect a specific script by its digest. Each new workflow must bind its own inputs, parameters and output directory. [Skill selection and reuse](docs/project-skills.md) explains the checks, privacy limits and how to turn off learning.

A separate account index records recurring failures by tool, error class and input type. At most three short reminders enter a model request. A corrected sandbox run earns credit only after the answer passes review with matching execution evidence. The agent must still validate the current inputs.

### Searching local papers

The literature tool can combine curated sources and paper metadata with page excerpts from a private SQLite FTS5 index. Build the index offline from a trusted, shared PDF collection and export its absolute path before starting the server.

```bash
python -m bimem_agent.knowledge.page_index /absolute/path/to/papers /absolute/path/to/new-index.sqlite
export BIMEM_PAPER_INDEX=/absolute/path/to/new-index.sqlite
```

Use a fresh filename for each snapshot. The index contains paper text. Anyone with access to the literature tool can retrieve excerpts from this collection. Keep it outside the repository and include only papers intended for that audience. Results identify the page and document hash. The optional legacy model runs on local misses only when explicitly requested. See [retrieval and recovery](docs/project-skills.md#retrieval-and-recovery).

### Example: screening membranes for CO₂/N₂ separation

![Parallel GCMC, cDFT and MD calculations feed into verification, recovery and candidate ranking](docs/figures/05_scheme1.png)

*The curves and rankings illustrate the workflow, not results from a simulation run.*

### Example: designing COFs for ethylene and ethane separation

> Select three COF seeds with editable trifluoromethyl groups using Frank–Wolfe. Replace one CF₃ group with CH₃ per seed and rebuild the structures. Compare directional transport and adsorption with the parent structures. Cross-check uptake with Uni-MOF and explain conflicting rankings.

With the optional site models configured, the analyst passes the selected recipes to PORMAKE and sends the resulting structures to two independent prediction jobs. The reviewer checks the structure hashes, model receipts and gas order. A screen can return zero hits. A high predicted ratio alone leaves membrane performance unverified.

[Setup and workflow](docs/membrane-workflow.md) · [Inverse design](docs/membrane-inverse.md) · [Transport and uptake](docs/membrane-surrogate.md) · [Uni-MOF](docs/unimof.md)

## Quick start

The following starts a local development environment. Configure the model service and scientific software for your own deployment. Do not commit keys, personal accounts, run results, or local configuration to the repository.

### Backend

```bash
git clone https://github.com/Yong-Q/Sep-Pilot.git
cd Sep-Pilot
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
cp .env.example .env
# Set your model service configuration in .env; do not commit it
set -a
source .env
set +a
uvicorn api:app --host 127.0.0.1 --port 8000
```

The backend accepts Anthropic-compatible model services configured through the environment or local `env/settings.json`. To use the Codex CLI provider, set `BIMEM_MODEL_PROVIDER=codex_cli` before starting the backend. The verified configuration used `BIMEM_CODEX_MODEL=gpt-6.2-sol` with medium reasoning effort. The backend account needs a signed-in Codex CLI, Node.js and Bubblewrap (`bwrap`) on its path.

On a Linux backend configured for local sandbox execution, set `BIMEM_SANDBOX_ALLOW_LOCAL=1` to enable isolated data analysis and plotting outside a Slurm allocation. This allows the backend to generate a report from existing results. Network access is configured separately.

### Frontend

In a second terminal:

```bash
cd frontend
npm ci
PORT=5001 npm start
```

Open `http://localhost:5001`. The development server proxies API requests to `http://localhost:8000`; adjust the frontend proxy configuration if the backend uses another address. The React development server's default port can also be used, provided the backend allows that origin.

### Command line

```bash
python -m agents --list-agents
python -m agents -i
```

## Scientific software configuration

The distribution provides interfaces and workflow code. Users or deployers install the external scientific software. Configuration is read from local `config/runtime.json`, or from the file named by `BIMEM_RUNTIME_CONFIG`. Replace these example paths with the **absolute paths** for your environment:

```json
{
  "paths": {"agent_env_python": "/opt/science-env/bin/python"},
  "software": {
    "lammps_executable": "/opt/lammps/bin/lmp_mpi",
    "mpi_executable": "/opt/mpi/bin/mpirun",
    "lammps_interface_executable": "/opt/science-env/bin/lammps-interface",
    "string_tst_executable": "/opt/string/bin/GPU_string_polyatmoic",
    "string_tst_generate_script": "/opt/string/generate_string_inputs.py",
    "xtb_executable": "/opt/xtb/bin/xtb",
    "guest_forcefield_script": "/opt/guest-tools/build_guest_forcefield.py"
  }
}
```

**MD uses your installed LAMMPS and MPI.** Set their executable locations in this configuration. The MD Python environment also needs ASE. If additional dynamic libraries are required, set `software.lammps_library_path`. For cluster submissions, compute nodes must be able to access the selected programs, inputs, and working directory. Install and check other tools according to their deployment configuration.

The MD worker checks the configured native Hydra launcher on the execution host before structure conversion. If the loader reports a missing versioned Slurm library, the worker can retry the version check using that exact library in a trusted system Slurm directory. It keeps the selected MPI installation and records the check in the result. Custom launcher wrappers are left untouched. A successful check on a login node does not establish compute-node readiness.

The optional guest force-field adapter requires a site-installed Python script accepting `--input`, `--name`, `--outdir` and `--charge`. Provide MOL, MOL2 or SDF with verified connectivity and an integer molecular charge. An optimized XYZ alone lacks bond orders. An installation check verifies the interpreter and adapter syntax. Verify the solver and its external dependencies on a compute node before relying on the results.

Slurm partitions, nodes, resource budgets, and software paths vary by site. Configure them for your environment rather than treating an individual cluster's policy as a universal default. See [runtime configuration and recovery](docs/runtime-recovery.md).

## Results and validation

Workflow job states, tool receipts, and files help trace result provenance. `prefinish` means a tool has returned and the result still needs subsequent checks; a failed or pending node should not be treated as complete. Assess report and figure contents, units, sources, and unverified items against the research question. A short test does not replace convergence or physical validation.

### Complex task validation

In a 30-question GPT evaluation, 24 tasks reached a checked answer on the first attempt. Repeating the six failed tasks after fixes raised the cumulative count to 28 within the test windows. Two pinned MPI jobs exceeded the 900-second window. Replaying their saved completion notifications after the jobs finished delivered both answers without resubmission. These results span multiple development snapshots. [Evaluation scope and limitations](docs/scientific-delivery-checks.md#complex-task-evaluation)

For surface area and density, Zeo++ now supports `properties=surface`. Use `properties=all` for pore volume or void fraction. Select `thermo_only=true` for MD time series when a downstream step does not require a final CIF. The [optional GPT Messages adapter](docs/gpt-messages-bridge.md) keeps tool execution under application control.

### Paired Zeo++ benchmark

Sep-Pilot completed the computations and answers for all 20 paired tasks without per-task operator intervention. Independent scoring found that **20/20** Sep-Pilot tasks and **5/20** tasks from a local SimMOF adaptation met all five delivery criteria. Sep-Pilot's internal review verified 19 tasks directly. The remaining answer passed independent review against its native outputs.

| Timing subset | Pairs | Sep-Pilot median | Local SimMOF median |
|---|---:|---:|---:|
| Native results and replies from both systems | 18 | 277 s | 358 s |
| Both used the requested settings | 14 | 242 s | 358 s |
| Both passed all delivery criteria | 5 | 526 s | 363 s |

Both systems used the same GPT model, prompts, source structures and Slurm requests. The local SimMOF adaptation ran with retrieval disabled because its corpus was unavailable. Scoring was non-blinded and wall-clock timing includes queueing. [Protocol and scoring details](docs/scientific-delivery-checks.md#paired-zeo-benchmark)

### Release regression checks

The release at `5dff250` passed 5,053 backend tests with eight skips and all 89 frontend tests. The production frontend build passed.

### December 28, 2026 regression checks

The release candidate at `ec0a230` passed 4,133 backend tests with seven skips. The follow-up passed 402 targeted tests covering English execution requests, DAG transitions, isolated PDF output and recovery from malformed model corrections. A live model run submitted an explicitly authorized English request and delivered the computed result in chat. Two operator-assisted report replays produced PDFs from verified Zeo++ and machine-learning job artifacts, with no new simulations or model training.

For offline PDF generation, the sandbox tool guides the agent to Matplotlib PdfPages and Pillow. A failed script can receive its isolated execution error and try a correction while retaining the original inputs, output declarations and authorization. [Sandbox recipe reuse and tool extension](docs/project-skills.md)

### December 29, 2026 delivery checks

Four new Zeo++ questions ran in fresh GPT sessions on both the baseline and the updated code. Both revisions produced the requested numerical outputs for all four. The baseline returned three complete numerical answers and verified two. The updated code returned and verified all four. New GCMC, cDFT, MPI MD and cross-tool tasks returned four correct numerical answers. Three included every requested deliverable on the first attempt. The cDFT answer lacked a verified database query and download links.

A separate sandbox test injected a missing parenthesis into a Python analysis. The updated workflow sent a bounded diagnostic to the assigned model and obtained a correct result on the second execution. Both revisions already repaired a wrong column name. These small, targeted checks cover workflow behavior. They cannot establish physical convergence or performance across arbitrary tasks.

See [delivery checks and operator configuration](docs/scientific-delivery-checks.md) for the test design and operational limits.

### December 12, 2026 branch validation

| Check | Observed result |
|---|---|
| UI and backend regressions | All 77 frontend tests passed and the production UI built successfully. A focused backend run passed 132 tests. The final sandbox run at `9a60231` passed all 32 selected data, figure and report tests. |
| Concurrent edits | Five conversations completed ten dependent reads. The paused conversation used its revised parameter, and every node executed once. |
| Browser recovery | Firefox submitted a task with a moved result file. The agent found the file and returned 2.75 mmol/g without user intervention. Removing a duplicate supervisor lookup reduced model calls from seven to five. The two runs took 98.29 s and 57.25 s respectively. |
| Live Slurm workflow | Of ten CPU jobs, three completed, one was deliberately cancelled after starting and six reached their two-minute limit. The timed-out jobs kept their dependent reads blocked. Two of the completed jobs reran all six numerical checks in batches. Both readers verified the results and the DAG completed. |

The Slurm test supplied numerical scripts and authorization. GPT planned the DAGs and reviewed the read receipts, and the native executor submitted and monitored the jobs. The timings above describe individual runs. The validation record includes each fix, its test scope and the intermediate full-suite failures. [Detailed branch validation](docs/autonomous-science-validation.md)

Repository checks on a Linux host with local sandbox support

```bash
BIMEM_SANDBOX_ALLOW_LOCAL=1 python -m pytest tests -q
cd frontend
CI=true npm test -- --watch=false --runInBand
npm run build
```

Some integration tests require external scientific programs or data and may be skipped if dependencies are unavailable. Automated tests cover code contracts and simulated cases; they do not validate every local installation, cluster condition, or scientific conclusion. See the [changelog](CHANGELOG.md) and [runtime documentation](docs/runtime-recovery.md) for changes and their scope.

## License

Copyright © 2026 **Yong-Q**.

Sep-Pilot is source-available under the **[PolyForm Noncommercial License 1.0.0](LICENSE)**. Personal research, study, experimentation, education, and qualifying noncommercial institutional use are permitted under its terms. **Commercial use is not permitted without a separate license from the author.**

## Author

Created and maintained solely by **[Yong-Q](https://github.com/Yong-Q)**.
