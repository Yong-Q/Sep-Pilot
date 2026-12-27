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

## Extending the guides

Keep short scientific guidance and search terms in the reviewed skill records. List only real registry names. Use separate roles for planning, inspection and execution. Run `tests/test_project_skills.py`, `tests/test_result_guidance_routing.py` and `tests/test_sandbox_recipe.py` to check ownership, selective loading and evidence isolation. Uploaded files, generated scripts and external skill directories are not automatic instruction sources.
