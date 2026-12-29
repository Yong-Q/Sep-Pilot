# Project skills

## Discovery

`discover_skills` is a read-only planning tool. The application ships 31 short guides in [project_skills.py](../agents/project_skills.py). They cover the 27 project catalog IDs plus membrane inverse design, machine learning, sandbox analysis and workflow recovery. Catalog aliases resolve to the same guide. The legacy catalog's command wrappers and workstation paths do not enter the model request.

| Request | Result |
|---|---|
| `{}` | Skill IDs and recognized aliases |
| `{"query":"string-tst"}` | Path and barrier guidance, native tools and candidate roles |
| `{"query":"run_cdft"}` | The method guide for this registered tool |
| `{"query":"sandbox","output_format":"csv"}` | A data transformation guide and, if verified, one owned script reference |

Automatic selection uses the current task text or relevant failure context. The model can request a different skill when a match is incomplete. The catalog is advisory. Domain tools still pass through the normal role, scope, resource, approval and dispatch checks. Read the live schema to resolve missing arguments. Inspect the runtime to verify the installation.

The request includes at most four guide summaries. Selected IDs and hashes appear in the model call's `history_compaction.project_skills` metric when present. The history preserves the original user messages. The metric shows which guides were provided and makes no claim about whether the model acted on them.

## Analysis and reporting

The result bridge checks the bundled guidance manifest and selects up to two additional pages from the task brief for layout, readability, chart type, captions or a writing section. Additional pages have a combined 16 KiB budget. This selection needs no extra model request. The [figure style](llm-result-plotting.md) remains overridable.

An explicit output format enables session-local recipe lookup. Supported values are `csv`, `json`, `txt` and `file`. The last value is a generic binary or document category. Verify the actual file format before adapting the script. Discovery checks at most one matching completed step in the current approved graph, in reverse graph order. A missing or inconsistent receipt yields no candidate. A successfully corrected script can be retrieved by its final path and digest. The reference never automatically registers code or grants a retry.

## Cross-conversation learning

The web service learns from eligible `run_analysis_sandbox` steps referenced in a completed, independently reviewed and published answer. It records the final successful attempt, including a corrected script when applicable. It does not backfill older conversations, train model weights, install a global tool or grant execution rights.

1. **Index.** A private file in `data/state` retains up to 48 references per account and model connection, with at most four checked steps per publication. Each record binds a workflow version, step, execution token and evidence digest. Fixed labels describe the upstream tools, input and output types and possible operations. No script bodies, source data, free-form descriptions or chat transcripts are copied into the index.
2. **Discover.** A new conversation can receive up to two brief hints for a relevant task. The agent can ask `discover_skills` for `{"output_format":"csv"}` or another supported output format even before creating a DAG. The response separates the local `script_candidate` from account-level `learned_recipes`. Operation labels come from Python syntax and may be approximate. They are search hints only.
3. **Inspect.** Pass the full `script_sha256` as `recipe_sha256` to the same tool. A matching authenticated request rechecks the source DAG, approved node, successful attempt, checkpoint, script, input and output hashes. The next model request can inspect up to two distinct scripts as untrusted data, including a side-by-side comparison. Each read requires its own verified tool receipt. The saved discovery reply carries a reference. An edited or retired source workflow cannot supply the old reference. A stale hint can still appear if files changed after indexing.
4. **Adapt.** Check formulas, units, column meanings, thresholds and ordering against the new question. Bind current data, declare fresh outputs and use the normal approval, sandbox and review flow. The new execution produces its own evidence. Results, permissions and validation verdicts do not transfer.

The planner may write a fresh method when a hint is unsuitable. `history_compaction.recipe_hints` records methods offered and `recipe_reads` records the digests expanded for a model request. `recipe_inspected` identifies the first one for compatibility. Neither metric proves that the model used the method.

Only offline scripts of at most 12 KiB are eligible. The filter rejects obvious credentials, network access and host paths. Static checks cannot detect every embedded private value. Keep confidential data in declared inputs. Inspected code is sent to the configured model, and newly authored scripts and answers can include content adapted from it. Changing the configured provider or base URL starts a separate lookup scope. To disable account-level indexing and retrieval, set `BIMEM_LEARN_RECIPES=0` and restart the web service. This leaves existing references on disk. Deleting the original conversation retires its DAG and prevents further lookup through these references.

## Extending the guides

Keep short scientific guidance and search terms in the reviewed skill records. List only real registry names. Use separate roles for planning, inspection and execution. Run `tests/test_project_skills.py`, `tests/test_result_guidance_routing.py` and `tests/test_sandbox_recipe.py` to check ownership, selective loading and evidence isolation. Uploaded files, generated scripts and external skill directories are not automatic instruction sources.

## Retrieval and recovery

### How a new conversation uses prior failures

The service uses the same authenticated account scope and learning switch as the sandbox recipe library. It stores up to 96 combinations of registered tool, error class and input type. The last 512 event digests prevent double counting during repeated checkpoint publication. A recurrence is a new event after a recorded correction. Failure records contain counts, digests and timestamps. Suggestions come from a fixed set of short instructions. The index excludes source rows, paths, scripts, credentials and free-form error messages.

The planner and repair roles prefer a matching recent error, then a matching active tool and input type, reviewed corrections and recent activity. They receive at most three distinct reminders. The current model request can also refer back to an older file read or search by its evidence identifier. Long requests shorten those observations only after matching the receipt, tool arguments and original result hash.

A recorded failure alone never promotes a repair. A sandbox correction needs changed source code, a successful final isolated attempt, the same producer and execution token, a complete workflow and a reviewed publication. Counts cover recognized errors. They cannot guarantee that an error will never recur. Set `BIMEM_LEARN_RECIPES=0` to disable indexing and retrieval for both stores.

### How recovery affects a calculation

- The cDFT analysis step follows a verified direct producer to its job directory. An explicit output moved by a repair requires matching job IDs and exact prior and replacement paths. Existing files and ambiguous bindings remain untouched.
- When the question changes, a pending offline table export can accept a narrow, requested extension. Changes to data sources, network access or a running step still require review.
- A process restart during review can resume the unchanged scientific draft for a completed workflow. The service checks turn ownership, goal, attempt tokens, job IDs and file hashes, acquires the conversation lock and runs the normal review again. A different turn, a live reviewer or an unresolved question prevents recovery.

### Local literature

The operator builds an immutable SQLite FTS5 snapshot and sets `BIMEM_PAPER_INDEX` before launch. The server opens this file read-only. It combines page hits with curated knowledge and paper records. Hit text is limited to 420 characters per page, with one page per document and at most ten page hits. The tool uses keyword search with selected Chinese aliases and may miss synonyms, scanned images or mathematical notation. Excerpts provide leads for reading. A page hit alone cannot verify a scientific claim. Use `web_fallback=false` for a local-only query. Set `use_legacy_rag=true` to allow the optional legacy model on a local miss.

### Checking a slow computation

JobWatch samples local Slurm batch steps after two minutes and combines eligible job IDs into a bounded read. Two low CPU observations at least 55 seconds apart can produce a progress warning after three minutes. Independent MPI steps may account for CPU separately. Inspect the solver log and the allocated node before concluding that a calculation stalled. The task view distinguishes Slurm cleanup from execution. Neither warning can cancel a job, grant a retry or certify numerical results.

For cDFT sites with slow shared storage, an operator can opt into the existing job-local staging worker. This example requests a 2 GiB scratch budget per job, plus 512 MiB of free space in reserve. The site must support local disk, rsync and atomic publication to the shared filesystem. A memory-backed filesystem needs a separate executable-specific memory budget.

```bash
export BIMEM_CDFT_SCRATCH_POLICY='{"enabled":true,"root":"/tmp","capacity_mb":2048,"reserve_mb":512,"sync_seconds":60,"on_unavailable":"shared"}'
```

An explicit installation policy takes precedence. If the required capabilities are unavailable, this example falls back to shared execution before starting the solver. A started calculation never falls back automatically. Periodic snapshots are diagnostic only. The worker checks each closed output against the local manifest and publishes an execution receipt for downstream collection. A failed publication preserves local evidence. Treat a timeout with partial files as incomplete until the execution and collection evidence has been reconciled.
