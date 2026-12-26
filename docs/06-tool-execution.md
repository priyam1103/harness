# 06 — Tool execution: timeouts, retries, rate limits, malformed calls

**Code:** [`src/harness/toolcall.py`](../src/harness/toolcall.py) (`call_tool`, `RateLimiter`, `classify`), [`src/harness/agent.py`](../src/harness/agent.py), [`src/harness/guardrail.py`](../src/harness/guardrail.py)

## Context

Originally a tool ran exactly once; any exception went straight to the model. A hung tool was only caught by the watchdog after 90s — by restarting the whole worker. Temporary network blips were left to the model. Rate limits weren't handled at all.

## Decisions

### Handle failures at the lowest level that can fix them
```
tool level   → timeout, retry temporary errors, rate-limit pauses   (toolcall.py)
model level  → a clear error the model can act on                    (the ToolMessage)
agent level  → restart from checkpoint                               (supervisor.py)
worker level → "[worker failed]", others continue                    (supervisor.py)
```

### Timeouts per tool, bounded by the agent's time left
Each tool's `timeout` comes from the registry; the effective timeout is `min(tool timeout, agent's remaining time)`. Tools that wait on you or other agents (`ask_user`, `task`, `delegate`, `revise`) have none.
- **Rejected — the model setting a timeout per call:** every tool would need an extra argument (impossible for MCP tools) and small models guess badly. The model already decides time through the agent's time limit.

### Classify errors before deciding
- **rate_limit:** 429 / "too many requests" (plus any "retry after N" in the text).
- **temporary:** timeouts, connection errors, 5xx.
- **permanent:** everything else (file not found, bad arguments, permission denied) — sent to the model immediately; retrying wouldn't help.

### Retry only what's safe to repeat
| | temporary error | timeout | permanent |
|---|---|---|---|
| **read-only tool** | retry | retry | to the model |
| **anything else** | to the model, "wasn't retried, may change things" | **"may or may not have happened — check first"** | to the model |

- Up to `TOOL_MAX_ATTEMPTS` (3) tries, waiting 1s then 2s with jitter, never past the agent's deadline.
- **A hang is the most uncertain case for writes** (the request may have succeeded and only the reply was lost), so writes are never retried on timeout — the opposite of the intuitive "retry if it hung".
- After a write's outcome is unknown, the model is told to **verify first** (e.g. `read_file`), and to ask you if it can't.
- The model only hears about a failure after retries are exhausted, as one summary: what was called, what failed, how many attempts, what to try next. Successful retries add "succeeded on attempt N".
- **Rejected — idempotency keys:** the production answer for payment/order APIs; unnecessary for local files and search.

### Rate limits belong to services, managed by one shared limiter
- **Groups, not tools:** `web_search` → `bing`; every tool of an MCP server shares that server's group.
- **One `RateLimiter` for all agents** — parallel workers are what cause bursts.
- **Reactive:** a 429 pauses the whole group for `retry_after` (or a backoff); every agent waits it out. If the pause is longer than an agent's remaining time (or `MAX_RATE_WAIT`), the model is told to continue with other work.
- **Proactive:** a cap on simultaneous calls per group (`GROUP_CONCURRENCY`, `bing: 2`, default 4).
- Jitter when a pause ends so workers don't all retry at once.
- MCP tools usually don't pass HTTP headers through, so 429s are recognised from the error type/text.

### Malformed tool calls get answered, not dropped
- **Invalid JSON:** LangChain puts these in `invalid_tool_calls`, which the loop used to ignore → the turn ended with a blank reply. Now each gets an error ("arguments aren't valid JSON: …, send it again"). They're stored as normal tool calls (`{"invalid_json": raw}`) because OpenRouter rejected an answer paired with an invalid call; verified on Ollama and OpenRouter.
- **Unknown tools:** "There's no tool named X. Available tools: …".
- **Wrong arguments:** Pydantic validation errors come back to the model, which fixes the call.
- All error results carry `status="error"`.
- **Rejected — auto-repairing broken JSON:** a wrong guess would run a tool with arguments the model didn't mean.

## Optimisations done

- Hangs become errors in seconds instead of a 90s worker restart.
- Flaky reads (search) recover silently; the model's turns aren't spent on network blips.
- One parallel burst can't trip a rate limit repeatedly: the whole group pauses.
- Malformed calls are recoverable; repeats of them are caught by LoopGuard.

## Known limitations

- Synchronous tools that time out keep running in their thread (Python can't kill it); harmless for reads, one more reason writes report "outcome unknown".
- No adaptive speed: the limiter pauses on 429 but doesn't learn a slower rate.
- No configured per-service limits ("5 per minute").
- No circuit breaker: a tool that's down for everyone is retried by every agent.
- "Succeeded but wrong" results (CAPTCHA pages, empty results, MCP `isError` content) pass as success.
- No output size cap.
- Tool calls in one reply run sequentially.

## Future work

- **Adaptive rate (AIMD):** halve a group's rate on 429, raise it slowly on success.
- **Known limits per group** (token bucket, e.g. `"bing": "10/min"`).
- **Circuit breaker per tool:** N consecutive failures across all agents → "down" for a cooldown; calls fail instantly.
- **Tools report their own failures:** CAPTCHA detection in `web_search`, binary detection in `read_file`, respect MCP's `isError` flag, mark empty results.
- **Output caps** with paging (`offset`/`limit`).
- **Parallel tool execution within a reply:** approvals first (in order), then read-only tools run concurrently (`asyncio.gather`, still subject to group caps), writes sequentially in order, results recorded in the original order. The model already signals independence by batching calls in one reply.
- Atomic writes (temp file + rename) and per-path locks between workers.
