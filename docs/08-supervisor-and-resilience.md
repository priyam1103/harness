# 08 — Supervisor and resilience

**Code:** [`src/harness/supervisor.py`](../src/harness/supervisor.py) (`run_supervised`, `Checkpoint`, `watchdog`), [`src/harness/main.py`](../src/harness/main.py), [`src/harness/mcp.py`](../src/harness/mcp.py)

## Context

Agents can fail (provider down on both primary and fallback, a hung call, a crash) or run too long. The goal: a failure should never lose finished work or take down the session, and a long-running agent should be visible and bounded.

## Decisions

### Checkpoint every step
After every model reply and every tool result, the agent's full message list is saved to `.harness/checkpoints/<session>/<agent>.json` (LangChain `messages_to_dict`; written to a temp file then renamed, so a crash never leaves half a file). Git-ignored.

### Recover from the checkpoint, not from scratch
On failure (exception, hard time limit, watchdog stall), `run_supervised` restarts the agent **with its saved messages** — up to `MAX_RECOVERIES` (2). The model sees its earlier calls and results and continues.
- **Interrupted tool calls:** a call that never got a result is answered before restarting — "call it again" for read-only tools, "may or may not have happened, check first" for others — so the model decides instead of Harness repeating a write blindly.
- **After the last recovery:** returns `[worker failed] <reason>` plus the partial work; the parent continues with it.

### Who retries: the supervisor for infrastructure, the parent for tasks
- **Infrastructure failures** (provider down, hang, crash) → retried automatically by the **supervisor**, which is separate from the agent (an agent can't judge its own crash) — the Erlang "supervision tree" idea.
- **Task failures** (weak, incomplete, impossible, time limit) → decided by the **parent** (the main agent re-calls `task`; the lead uses `revise` or re-delegates).

### Time limits, chosen by the model
- The lead sets `time_limit_s` per subtask; the main agent sets it per `task`. Clamped to 30–600s, default 120s. The time keeps counting across recoveries.
- **Soft limit:** between steps, past the limit → final report (`[time limit reached]`).
- **Hard limit:** soft + 60s → a step stuck mid-call is cancelled (counts as a failure → recovery).

### A watchdog in code, not the model
Every 30s: print each agent's step, time used vs. limit, the running tool, "waiting" or "no progress for Ns"; cancel agents with **no progress for 90s that aren't waiting** so they recover.
- **Rejected — the model checking in every 30s:** costs a request per check (6 extra requests for a 3-minute run on a 50/day free tier) and almost always concludes "fine". The model is reserved for events.
- **Waiting isn't stuck:** prompts, `ask_user`, and tools that wait on other agents (`task`, `delegate`, `revise`) are marked waiting.

### No single failure takes down a request or the session
| Failure | Handling |
|---|---|
| a worker / subagent | recovered, or returns `[worker failed]` while others continue |
| the main agent / lead | supervised too: recovered, or `[agent failed]` with partial work kept in memory |
| a corrupt checkpoint | "unreadable, starting over" from the original prompt |
| a send fails entirely | `error> …`, the session continues |
| Ctrl+C during a request | cancels just that request (`cancelled>`); at `you>` it exits |
| an MCP server fails at startup | skipped with a warning; the others load |

## Optimisations done

- Recovery keeps all work done so far (verified by test: the pre-failure tool result survives; the model is called 3 times, not restarted).
- Status visible every 30s; stuck agents recovered automatically.
- Failure isolation at every level.

## Known limitations

- Recovery retries **immediately**, with no delay — a short outage can use up both recoveries.
- A cancelled request isn't kept in memory (the next prompt continues from the turn before).
- Supervisor events (recoveries, watchdog lines) appear in the terminal but not in the session log.
- The hard-limit and stall paths were verified by tests, not by a real outage.
- Checkpoints accumulate in `.harness/` (no cleanup).

## Future work

- Backoff between recoveries.
- Write supervisor events (recoveries, watchdog, cancellations) to the session log.
- `harness --resume <session>` from checkpoints plus a durable chat checkpointer ([10](10-memory-and-persistence.md)).
- Checkpoint retention / cleanup.
- Model consultation on events (extend a worker's time when it's still progressing).
