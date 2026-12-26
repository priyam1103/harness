# 14 — Observability

**Code:** [`src/harness/agent.py`](../src/harness/agent.py), [`src/harness/main.py`](../src/harness/main.py), [`src/harness/supervisor.py`](../src/harness/supervisor.py), [`src/harness/toolcall.py`](../src/harness/toolcall.py)

## Context

"I don't see continuous agent-level logging in my terminal, like Claude shows." To learn from the harness — and to compare models and modes — every step has to be visible live and recorded afterwards.

## What's shown live

| Line | Meaning |
|---|---|
| `ai> …` before a tool | the model's one-sentence reason |
| `● tool(args)` / `⎿ result` | a tool call and the first line of its result (`(+N lines)`) |
| `Allow? [y/N]` | approval prompt |
| `↳ [w1 title] …` | lines from a worker or subagent |
| `● round 1: 3 worker(s)` | the lead delegating, with each worker's time limit |
| `[request: …]` | every model call: model, tokens in/out, cache, reasoning, cost |
| `⚠ repeat …` / `⚠ … retrying` / `⚠ failed …; recovering` | LoopGuard notes, tool retries, agent recovery |
| `⏳ … waiting` | waiting out a rate-limit pause |
| `⏱ 30s · …` | the watchdog: every agent's step, time vs. limit, running tool, waiting / no progress |
| `[context …]` / `[time … cost …]` | after each reply: context fill, session tokens, time, cost |
| `error>` / `cancelled>` | a failed or cancelled request; the session continues |

## What's recorded

`logs/session-<timestamp>.log`: header (model, mode), every message, every request's usage line, and every worker/subagent transcript inline (marked `----- subagent transcript -----`). Checkpoints in `.harness/checkpoints/` hold each agent's messages step by step.

## Decisions

- **Print as it happens** (`flush=True`) from inside the loop — simple, and good enough for a terminal harness. Streaming tokens wasn't added.
- **The log is built from the conversation**, so anything in the messages (tool results, notes, retry notes, `[loop detected]`) is logged automatically.
- **Readable, not machine-first** (`pretty_repr`), because the main reader is you.

## Optimisations done

- One consistent symbol vocabulary across agents and tools.
- Worker output tagged by worker, so parallel work stays readable.
- Per-request cost/cache lines make provider behaviour (caching, reasoning tokens) visible.

## Known limitations

- Supervisor events (watchdog lines, recoveries, cancellations, retries before success) appear in the terminal only, not in the log.
- No structured (JSON) log, no traces across agents.
- Model replies aren't streamed (they appear all at once).

## Future work

- Write supervisor and tool-layer events to the log.
- Structured JSONL alongside the readable log.
- Tracing (LangSmith or OpenTelemetry): one trace per request spanning every model call, tool call, worker, retry and cost.
- Stream model replies token by token.
- Evals: a fixed prompt set run after every change, also the proper way to compare models and modes.
