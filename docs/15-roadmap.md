# 15 — Roadmap and failure catalogue

Everything left to do, gathered from the topic docs, in a suggested order. Each item links to where it was discussed.

## Next (small, high value)

1. **Parallel tool execution within a reply** (also makes resuming several subagents parallel — [16](16-thread-store.md)) — read-only tools concurrently, writes in order ([06](06-tool-execution.md#future-work)).
2. **Tools report their own failures** — CAPTCHA detection in `web_search`, binary files in `read_file`, MCP `isError`, empty results ([06](06-tool-execution.md)).
3. **Tool output caps** with paging ([09](09-context-caching-and-cost.md)).
4. **Today's date in prompts** ([07](07-subagents-and-lead-mode.md)).
5. **Supervisor events in the session log** ([14](14-observability.md)).
6. **Config validation at startup** (unknown `HARNESS_MODE` etc.) ([02](02-models-and-providers.md)).
7. **Backoff between recoveries** ([08](08-supervisor-and-resilience.md)).

## Then

- **Rate limits:** adaptive speed (AIMD), known per-group limits, circuit breaker per tool/server ([06](06-tool-execution.md), [12](12-mcp.md)).
- **Context:** trim old tool results past a threshold, then compaction ([09](09-context-caching-and-cost.md)).
- **Agent behaviour:** nudge on "announced but didn't act", deterministic claim checks, empty-reply retry ([01](01-agent-loop.md)).
- **Tools:** `fetch_url`; SearXNG as primary search ([13](13-web-search.md)); restrict file tools to the working folder ([05](05-tools-and-registry.md)); atomic writes and per-path locks.
- **Models:** `ModelInfo` (context window, capabilities, cost), fallback chain, `/model`, Anthropic `cache_control` ([02](02-models-and-providers.md), [09](09-context-caching-and-cost.md)).
- **Lead mode:** enforce worker tool budgets in code; `revise(fresh=True)`; a `compare` script ([07](07-subagents-and-lead-mode.md)).
- **Guardrails:** `edit` decision, session "always allow", prompt-injection markers ([03](03-guardrails-and-human-in-the-loop.md)).
- **LoopGuard:** near-repeats, ping-pong, repetitive text ([04](04-loop-detection.md)).

## Later (production)

- `harness --resume <thread-id>` from the thread store, `/new`, and a durable chat checkpointer ([10](10-memory-and-persistence.md), [16](16-thread-store.md)).
- Background delegation so the lead can watch workers live ([16](16-thread-store.md)).
- Tracing and evals ([14](14-observability.md)).
- Optional per-category result cache ([04](04-loop-detection.md)).

## Failure catalogue

Where every known failure mode stands today. ✅ handled · ⚠️ partly · ❌ not yet.

### Model and provider
| Failure | Status |
|---|---|
| Bad key / no credits / outage | ✅ local fallback |
| Rate limit (429) from the model provider | ⚠️ falls back immediately; no wait-and-retry on the primary |
| Model call hangs | ⚠️ caught by the hard time limit / watchdog (workers); no per-call timeout |
| Context overflow | ❌ no compaction (Ollama truncates silently) |
| Reply cut off (`length`) | ❌ not detected |
| Empty reply / refusal | ❌ treated as a final answer |
| Malformed or unknown tool calls | ✅ answered with clear errors |

### Tools
| Failure | Status |
|---|---|
| Tool raises | ✅ classified; permanent → model, temporary → retried if safe |
| Tool hangs | ✅ per-tool timeout |
| Temporary network errors | ✅ retried for read-only tools |
| Rate limits | ✅ shared pause per service + concurrency caps; ❌ adaptive/known limits |
| Write with unknown outcome | ✅ "may or may not have happened — check first" |
| Tool down for everyone | ❌ no circuit breaker |
| "Succeeded" but junk / CAPTCHA / empty | ❌ |
| Huge output | ❌ |
| Two workers writing one file | ❌ |
| MCP server fails at startup / mid-session | ✅ / ❌ |

### Agent behaviour
| Failure | Status |
|---|---|
| Repeating the same call | ✅ LoopGuard |
| Running too long | ✅ turn and time limits with final reports |
| Announces an action but doesn't act | ❌ |
| Claims work it never did | ❌ |
| Losing track in long contexts | ❌ (needs compaction) |

### Orchestration and runtime
| Failure | Status |
|---|---|
| Worker fails | ✅ recovered or isolated |
| Lead / main agent fails | ✅ supervised |
| Stuck agent | ✅ watchdog |
| Ctrl+C mid-request | ✅ cancels the request only |
| Config typos | ❌ |
| Cancelled/failed request loses its work | ✅ kept in the chat from the thread store |
| Interrupted subagents | ✅ marked `interrupted`; parent can inspect and resume them |
| State lost on exit | ⚠️ chat memory is RAM; the thread store and logs are kept (no reopen yet) |

### Security
| Failure | Status |
|---|---|
| Prompt injection via tool output | ⚠️ approval prompts only |
| Paths outside the project | ❌ |
