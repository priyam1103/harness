# 05 — Tools and the registry

**Code:** [`src/harness/registry.py`](../src/harness/registry.py), [`src/harness/tools.py`](../src/harness/tools.py), [`src/harness/graph.py`](../src/harness/graph.py)

## Context

Tools grew one by one (files, web search, `ask_user`, `task`, skills, MCP, `delegate`/`revise`). As retries, timeouts and rate limits were added, each per-tool rule landed in a different place: `INTERRUPT_ON` and `TOOL_TIMEOUTS` in `guardrail.py`, `WAITING_TOOLS` in `agent.py`, `metadata` set in four files, and hand-built tool lists in `graph.py`. Adding a tool meant updating several places, and forgetting one silently gave defaults.

## Decisions

### Separate the definition from the rules
- **Definition** — what the model sees (name, description, argument schema). LangChain's `@tool` builds it from the function; MCP servers bring their own. Sent with `bind_tools`.
- **Registry entry** — what the harness uses: one `ToolSpec` per tool.

```python
ToolSpec(name, tool, source, read_only, needs_approval, timeout, waits, rate_group, roles)
```

### Register where the tool is defined
`REGISTRY.register(read_file, read_only=True, needs_approval=False, timeout=10)` sits right under the tool. Tools built per request (`task`, `delegate`, `revise` — they need the model or per-request state) register only their rules by name; the tool object is supplied at request time.

### Rules come from declarations, never from names
Priority: our own registration → the MCP server's hints (`readOnlyHint`/`idempotentHint` → retryable; server name → rate group) → `TOOL_OVERRIDES` (yours) → safe defaults.
- **Rejected — guessing from names** (`get_*`, `list_*` look read-only): names lie (`get_or_create_user` writes). A wrong guess means silently repeating an action.
- **Scales to 1,000 tools:** rules are per *category of behaviour*, filled automatically from hints; per-tool config is only for exceptions.

### Safe defaults for the unknown
An unregistered tool needs approval, is never retried, and gets a 60s timeout.

### Roles decide who gets which tools
`roles` ⊂ {`main`, `lead`, `worker`}. `REGISTRY.for_role(role, **per_request_tools)` replaces hand-built lists. Workers get no `ask_user` and no way to start agents.

### Name clashes are errors
Two tools with the same name, or an MCP/skill tool trying to replace a built-in (e.g. an MCP `read_file`), raise an error instead of silently overwriting.

### One registry, global
`REGISTRY` is module-level; MCP and skill tools register themselves when loaded. Tests snapshot and restore it so tools don't leak between tests.

## The tool set

| Tool | read-only | approval | timeout | rate group | roles |
|---|---|---|---|---|---|
| `read_file`, `list_files` | yes | no | 10s | — | all |
| `write_file`, `create_file`, `delete_file` | no | yes | 10s | — | all |
| `web_search` | yes | no | 30s | `bing` | all |
| `load_skill` | yes | no | 10s | — | all |
| `ask_user` | no | no | none | — | main, lead |
| `task` | no | no | none | — | main |
| `delegate`, `revise` | no | no | none | — | lead |
| MCP tools | from hints | yes | 60s | server name | all |

`create_file` refuses to overwrite and `write_file` refuses to create, so the model must pick deliberately.

## Optimisations done

- Every rule for a tool in one record; five scattered tables removed.
- MCP tools configured automatically from server hints.
- Each agent sees only the tools its role needs (smaller tool lists = fewer tokens and fewer wrong choices).

## Known limitations

- `read_file` on a binary file raises a confusing decoding error; on a URL it fails (workers tried this when they wanted to read search-result pages).
- File tools can reach any path your user can.
- MCP hints are trusted as given (a mislabelled server could make a writing tool retryable).

## Future work

- `fetch_url` tool (read the page behind a search result) — clearly needed by research workers.
- Binary-file detection in `read_file`; `offset`/`limit` for paging large files.
- Restrict file tools to the working folder.
- `TOOL_OVERRIDES` in a config file (and per-server overrides in `mcp.json`).
- Per-tool output size caps declared in the registry.
