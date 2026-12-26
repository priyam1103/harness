# 09 — Context, caching and cost

**Code:** [`src/harness/main.py`](../src/harness/main.py) (`context_used`, `tokens_used`, `session_cost`), [`src/harness/agent.py`](../src/harness/agent.py) (`usage_line`), [`src/harness/models.py`](../src/harness/models.py)

## Context

To understand model usage per session, and to compare models and modes, Harness needed to show how full the context is, how many tokens were used, whether caching works, and what it costs.

## Decisions

### A context meter after every reply
`[context 6,295 / 1,048,576 tokens (1%) · session 23,321 tokens]`
- **context** = the main agent's last call (prompt + reply) vs. the model's window — how full the conversation is.
- **session** = every token processed since startup, subagents included (summed from `usage_metadata`, recursing into subagent transcripts).
- Context can *shrink* between turns: reasoning ("thinking") tokens count in the turn they're generated but aren't kept in history.
- **What it revealed:** Ollama was silently running a 4,096-token window; long conversations were being truncated. Now `num_ctx` is explicit.

### A usage line for every model request
`[request: model … · in 3,803 · cache read 2,304 / write 0 · out 388 (reasoning 215) · cost $0.000365]`
- Cache numbers from `usage_metadata.input_token_details` (OpenRouter); Ollama has none, so it shows `cache n/a` plus `prompt eval` time, which drops when its local cache is reused (measured 866 ms → 176 ms).

### Caching: rely on the provider, don't break it
**Harness implements no caching.** Providers cache the processed prompt by exact prefix match; Harness's job is to keep the prefix stable — fixed system prompt and tools first, history only appended, never edited.
- **Measured on DeepSeek:** ~73% of input tokens served from cache; each request reused the whole previous request, rounded down to **128-token blocks** (e.g. cache 2,304 = previous 2,391 rounded down).
- **Things that break it:** changing the system prompt or tool list mid-session (they're fixed at startup — never put the time in the system prompt), subagents (different prefix → own cache), compaction (rewrites history), fallback/model switches.
- **Not needed for DeepSeek/OpenAI/Gemini** (automatic). **Needed for Anthropic models:** they cache only with explicit `cache_control` markers — Harness gets no caching on Claude models today.

### Cost from the provider, not a price table
OpenRouter returns the real cost per call (`response_metadata["cost"]`), including cache discounts. Shown per request, per send (`cost this send`) and per session; subagent costs included. Ollama is `$0 (local)`. Paid models weren't run during development to avoid spending credits; free models show `$0.000000`.

### Time per send
`[time 30.0s · …]` — added for comparing single vs. lead mode.

### Full history on revise and recovery (for now)
A revised or recovered worker gets its **whole** transcript back. In a real checkpoint, 64% of a worker's ~4k tokens were tool results.
- **Why keep it:** nothing is lost, recovery needs it, and an identical prefix is the best case for caching — a shorter *different* history (a summary) would miss the cache entirely. Fewer tokens isn't always cheaper.
- **When it hurts:** Ollama's 32k window, big file reads, multiple revisions.

## Optimisations done

- Correct, explicit context windows per provider.
- A stable prompt prefix → high cache hit rates without any caching code.
- Per-request visibility of tokens, cache and cost; per-send and session totals.

## Known limitations

- No compaction: long sessions fill the window (one session reached 83% after reading a 680-line log twice, and the model degraded).
- No tool output size cap.
- Cost depends on OpenRouter's field (see [02](02-models-and-providers.md)).
- No caching on Anthropic models (no `cache_control`).
- When the fallback answers, the meter shows the primary model's window.

## Future work

- **Cap tool output** (~2–4k tokens) with paging.
- **Trim old tool results** past ~60% of the window (keep the record of calls, drop bulky outputs), before sending — never in the saved history.
- **Compaction:** summarise older turns near the limit, keeping the system prompt and the first user message verbatim.
- `cache_control` markers for Anthropic models.
- Per-send budgets (tokens / cost / time).
