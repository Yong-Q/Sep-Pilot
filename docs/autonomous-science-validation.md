# Autonomous science and concurrent workflow validation

This development branch starts from `797fe56`. The following cases describe the behavior users can check when reviewing it.

| Problem observed | Change | Verification |
|---|---|---|
| A tool receipt and a user's new condition could occupy the same message. Trimming the receipt also dropped the condition. | Preserve ordinary text from mixed messages and repair tool-call pairing at the cut. | Handoff memory tests preserve a pressure instruction while dropping an orphan receipt. |
| Restarting at a role handoff could resume the sender. | Persist the addressed brief and checkpoint after switching roles. Validate its recipient, conversation, turn, goal and plan on read. | A new Session imported the checkpoint and delivered the brief to its intended analyst. |
| A repair planner exhausted its evidence-read budget or returned tool markup as a proposal. The coordinator then received only call IDs. | Reserve a structured decision step, validate its evidence and pass the proposed edit and verification steps through the current incident. Scope the repair notification to its lifecycle turn. | In an isolated GPT-6.2 test a CSV field mismatch led to a proposal, explicit test-owner approval and an actual sandbox output of [1.5]. Original input and failed attempt remained available. |
| Pure-component uptake was used to draw an invalid mixture selectivity bound. | For explicit falsification questions, send the question and draft to a separate scientific critic that can check a counterexample without calling tools. | A GPT-6.2 smoke case correctly required both mixed-component loadings and a one-sided uncertainty bound. This adds a model call on that path. |
| Role overrides could select an unintended model. | Let the monitor inherit its configured model and pass the configured Codex model through the CLI adapter. | Independent sessions requested gpt-6.2-sol with medium effort. Five sample questions returned five correct means and standard deviations in 22.47 s wall time. |
| Overlapping DAG pollers could apply an old plan or claim a changed node. Identical line names could cross conversation boundaries. | Check owner and plan/goal/pause revisions inside the state transaction before changing the graph or claiming work. | Five isolated workflows, each with two dependent nodes, completed with ten calls and no retained leases. A paused workflow picked up its revised read limit; unrelated sessions progressed while another tool was held. |
| A queued correction stopped waiting after 120 seconds even though the UI promised automatic continuation. | Keep observing ownership until the previous tool exits; honor a newer pause or superseding turn. | Deadline, cancellation and replacement regression cases in test_queued_redirect_liveness.py. |
| A workflow event arriving during snapshot construction could be skipped. Idle browser tabs also occupied background threads. | Label the event with the observed revision and wake only subscribers of that conversation using asynchronous futures. | With five owners, 20 tabs and four worker threads, median time to schedule a local update was 0.25 ms versus 1231 ms in the previous broker. The synthetic idle wait was 250 ms. This measurement covers broker contention only. |
| Concurrent scripts sharing a directory could overwrite submit.sh; unrelated accounting steps and partial ID matches could masquerade as job completion. | Keep a unique immutable script for each local/remote submission, match the exact parent accounting row and require an exact job.done ID. | Five simultaneous mocked submissions kept distinct bytes; parent-cancellation, step-only and mismatched-marker tests exercise status recovery. |
| The operations panel hid several recovery events and treated an unconfirmed role as online. | Show independent supervisor and coordinator receipts with the current conversation's status. | Frontend tests and a Firefox test with synthetic HTTP events cover status, switching, refresh and narrow-screen layout. |

The live scientific probes use small synthetic inputs. Timing values describe individual runs on the test system. Local dispatch, model time, scheduler wait and result collection are distinct measurements.

## Slurm workflow lifecycle

The workflow binds a submitted job to its owner, scheduler and node. It advances dependent nodes after completion and result validation. Uncertain submissions and failed attempts retain their evidence for reconciliation or repair.

```mermaid
flowchart TD
    A["User approves the plan"] --> B["Coordinator saves the handoff and plan revision"]
    B --> C["Executor claims an eligible DAG node"]
    C --> D["Submit the job to Slurm"]
    D -->|Job ID received| E["JobWatch monitors the registered job"]
    D -->|Submission acknowledgement uncertain| F["Retain the script and reconcile the original submission"]
    F -->|Original job identified| E
    E -->|Pending or running| E
    E -->|Scheduler confirms requested cancellation| G["Preserve existing outputs and record the cancellation"]
    E -->|Failure or time limit| H["Send failure evidence for diagnosis and repair"]
    E -->|Completion confirmed| I["Collect and validate job-scoped outputs"]
    I -->|Validation failed| H
    I -->|Validation passed| J["Release ready downstream nodes"]
    J --> K["Analyze results and deliver requested figures or reports"]
```

## Scheduler and recovery checks

| Symptom | Change | Verification |
|---|---|---|
| Local submission timed out and auto mode tried the remote scheduler, although the first scheduler might already have accepted the job. | Return an uncertain submission receipt and preserve its script. Prepare the default output directory before calling the scheduler. | Nine simulator cases cover local and remote timeouts, wrapper entry points and first submission in a fresh directory. |
| A user-requested stop on a Python job produced advice to reduce RASPA cycles. | Confirm the scheduler cancellation against the stored stop request before generating any solver diagnosis. | Real job 172444 reached RUNNING and then CANCELLED. Replaying its stop intent took 0.042 s and yielded a cancellation receipt. |
| A purged job could inherit a preceding GCMC result or the wrong retry script from a shared directory. | Bind the archived script to the submission receipt and require job-specific completion evidence. Older native GCMC jobs can use their own Slurm stdout completion line. | Tests cover stale data, conflicting marker IDs, missing work directories, and legacy local and remote stdout evidence. |
| Older repair events could raise an exception before the repair planner started. | Allow read-only planning with a partial evidence record and require verifiable evidence before a patch or retry. | Eight previously failing cases passed. Six repair and report suites passed 43 tests. |
| The live UI recovery test snapshot omitted the skills loaded by the orchestrator. | Copy the role skills into the isolated snapshot, forward model-call options and surface backend errors immediately. | The real browser reached the orchestrator, which called the native evidence tools through the API. |

## December 12 branch acceptance

The acceptance driver supplied the numerical scripts and test-owner authorization. GPT-6.2 planned the DAGs. The native workflow executor submitted jobs, monitored Slurm and dispatched dependent reads. The verifier received the stored read receipt, path, owner and call ID.

- Ten actual CPU jobs ran on one cluster. Three completed, one was stopped after RUNNING, and six hit their two-minute limits. The six had written correct partial values. Their dependent reads stayed blocked.
- Two of the three completed jobs reran all six checks in batches. Each used one CPU and 128 MiB, waited 22 seconds and ran for 100 seconds. Both dependent readers succeeded and the DAG reached completed. The six checks covered harmonic energy, inertia, random-walk diffusion, Boltzmann averaging, numerical quadrature and a Fourier coefficient.
- Firefox submitted a missing-file task through the React UI and the authenticated API. The agent recovered the moved file from its source index and reported 2.75 mmol/g without user intervention. Before suppressing the duplicate supervisor lookup the run took 98.29 s and seven model calls. After the change it took 57.25 s and five calls. These are two observations of the same fixture; provider latency varies. Repeated failures still escalate.
- The frontend production build succeeded and all 77 frontend tests passed. A large backend run at intermediate commit a341957 had 3,334 passes, 41 failures and five skips. The failures included eight old repair-event regressions, one cDFT input-publication fixture and 32 environment-dependent sandbox cases. Use the scoped rerun results when evaluating those paths.
- Application startup now preserves already migrated account and conversation files. Tests verify unchanged content retains its inode and modification time while permissions are hardened.

- JobWatch now retains the submitting owner and scheduler for status and cancellation. Concurrent registration of an identical numeric ID by a second scheduler preserves the first watch and returns a reconciliation receipt for the accepted second job. Ten focused tests cover simulated scheduler collisions and concurrent store writes; a 381-test DAG/scheduling run passed. Historical receipts without a host retain local semantics. Remote resource retargeting requires a remote node inventory.

The 32 sandbox failures from the intermediate home run shared a configuration issue: the native plotting and data executor did not consistently honor the local-sandbox setting. With the existing operator setting enabled, all 32 cases passed in 65.75 seconds on home using the actual namespace sandbox. The unconfigured path still declines local execution. A separate regression verifies file and network isolation during execution. The final 132-test focused rerun passed in 15.80 seconds with test storage on local scratch. Under concurrent I/O one earlier run exceeded the 15-second five-user deadline; that case separately completed its ten nodes in 7.03 seconds.
