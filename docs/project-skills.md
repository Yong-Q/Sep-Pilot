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
