# 12 — MCP

**Code:** [`src/harness/mcp.py`](../src/harness/mcp.py), [`src/harness/registry.py`](../src/harness/registry.py) (`register_mcp`)

## Context

Harness should use tools from any MCP server, configured without code changes.

## Decisions

### `langchain.mcp.MCPAdapter`, not `langchain-mcp-adapters`
The current LangChain docs replace the older `langchain-mcp-adapters` package (`MultiServerMCPClient`) with the built-in `langchain.mcp` (`MCPAdapter`, beta) — installed via `langchain[mcp]`. The beta warning is silenced.

### `mcp.json` in the standard format
```json
{ "mcpServers": {
    "math":    { "command": "python", "args": ["/path/to/server.py"] },
    "weather": { "url": "http://localhost:8000/mcp" } } }
```
Read from the folder you run `harness` from; missing file → no MCP tools.

### MCP tools are async-only → the loop became async
`MCPAdapter` tools raise `NotImplementedError` on sync `.invoke`, so `run_agent` moved to `ainvoke` and the whole app to `asyncio`.

### Each server connects on its own
A server that fails to start is skipped with a warning; the others load (previously one bad server crashed Harness at startup). With several servers, tool names are prefixed `<server>_<tool>` so they stay unique; a renamed tool still calls the server (verified by test).

### Rules from the server's hints
Each tool is registered with `register_mcp`: `read_only_hint` or `idempotent_hint` → retryable; server name → rate group; source `mcp:<server>`; otherwise safe defaults (needs approval, never retried, 60s timeout). Hints are treated as hints — they only ever enable retries, never anything riskier. LangChain exposes them in `tool.metadata["mcp"]["tool"]["annotations"]` (verified).

## Optimisations done

- Zero-code configuration; per-server failure isolation.
- Automatic, safe per-tool rules from hints; shared rate group per server.

## Known limitations

- Servers that crash mid-session: every call fails (no reconnect, no circuit breaker).
- Rate-limit headers usually aren't passed through by MCP, so 429s are detected from text.
- Elicitation, prompts and resources (other MCP features) aren't used; `langchain.mcp` doesn't support sampling/roots.
- Some servers print startup banners into the terminal.

## Future work

- Reconnect / health checks for servers that die mid-session; circuit breaker per server.
- Per-server and per-tool overrides in `mcp.json` (`"read_only": [...]`, `"cache"`, rate limits).
- Respect MCP's `isError` flag as a failure.
- Use MCP elicitation (servers asking the user) through `ask_user`.
