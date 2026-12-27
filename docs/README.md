# Harness design docs

One file per topic. Each records **what we decided and why**, the **alternatives we rejected**, the **optimisations already done**, the **known limitations**, and the **future work** — in the order the project was built.

| # | Topic | In one line |
|---|---|---|
| 01 | [Agent loop](01-agent-loop.md) | A hand-written `while True` loop inside one LangGraph node |
| 02 | [Models and providers](02-models-and-providers.md) | `provider:model` strings, OpenRouter + Ollama, local fallback |
| 03 | [Guardrails and human-in-the-loop](03-guardrails-and-human-in-the-loop.md) | Approval prompts, `ask_user`, turn limits, terminal input safety |
| 04 | [Loop detection](04-loop-detection.md) | LoopGuard: notes on repeats, escalation on the 4th; no caching |
| 05 | [Tools and the registry](05-tools-and-registry.md) | Tool definitions vs. tool rules; one `ToolSpec` per tool |
| 06 | [Tool execution](06-tool-execution.md) | Timeouts, safe retries, error types, rate limits, malformed calls |
| 07 | [Subagents and lead mode](07-subagents-and-lead-mode.md) | From a fixed pipeline to a lead that delegates, reviews and answers |
| 08 | [Supervisor and resilience](08-supervisor-and-resilience.md) | Checkpoints, recovery, time limits, watchdog, failure isolation |
| 09 | [Context, caching and cost](09-context-caching-and-cost.md) | Context meter, provider prompt caching, cost per request |
| 10 | [Memory and persistence](10-memory-and-persistence.md) | `InMemorySaver`, session logs, checkpoints; no database yet |
| 11 | [Skills](11-skills.md) | Progressive disclosure: names up front, full text on demand |
| 12 | [MCP](12-mcp.md) | `langchain.mcp`, per-server loading, hints into the registry |
| 13 | [Web search](13-web-search.md) | Why it ended up as Bing through local Chrome, and its limits |
| 14 | [Observability](14-observability.md) | What's printed and logged per request, step and tool |
| 15 | [Roadmap](15-roadmap.md) | Everything left to do, ranked, plus the full failure catalogue |
| 16 | [Thread store](16-thread-store.md) | One file per chat, one per subagent; cancel-and-continue; read tools for the parent |
| 17 | [Web app](17-web-app.md) | Streamlit chat with a live chat/agent tree, approvals in both windows, usage panel |

## Principles that run through every decision

1. **Keep the loop ours.** Harness uses LangChain for talking to models and LangGraph for state, but the agent loop is hand-written so every step is visible and changeable. LangChain's `create_agent` and its middleware were considered and rejected for that reason (see 01, 03, 07).
2. **Handle failures at the lowest level that can fix them.** Tool → model → agent → worker → session. Each layer only passes up what it can't fix (see 06, 08).
3. **Safe defaults for the unknown.** Unknown tools need approval and are never retried; unknown modes, models and servers are reported, not guessed (see 05, 06, 12).
4. **Rules from declarations, never from names.** A tool's behaviour comes from its registration, its MCP server's hints, or your override (see 05).
5. **Never lose finished work.** Turn limits, time limits, loop stops and failed recoveries all end with a report of what was done (see 01, 04, 08).
6. **The model decides content; the code guarantees mechanics.** The model plans, delegates and judges; the code enforces parallelism, limits, retries and recovery (see 07, 08).
