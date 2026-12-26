# 04 — Loop detection (LoopGuard)

**Code:** [`src/harness/loopguard.py`](../src/harness/loopguard.py), [`src/harness/agent.py`](../src/harness/agent.py), [`src/harness/guardrail.py`](../src/harness/guardrail.py) (`ask_loop`)

## Context

The only protection against an agent looping (repeating the same search, re-reading the same file) was the turn cap — which stops a loop eventually, after paying for every wasted turn, and can't tell "stuck" from "busy". A real run read the same 680-line log twice; workers repeated searches until cut off.

## Decisions

### Detect "same call, same result", not just "same call"
`LoopGuard` keys each call by tool name + exact arguments and remembers the last result.
- **Same call returning the same result** → a repeat (no progress).
- **Same call returning a different result** → progress or polling; the count resets.
This distinguishes a stuck agent from one whose job is to poll ("check the news every 5 minutes").

### Notes, then escalation
- **2nd and 3rd repeat:** the tool still runs; a note is appended to its result: "this is the 2nd time you called X with these exact arguments and got the same result…". The 3rd adds "next time you'll be stopped".
- **4th repeat:** escalate instead of running:
  - **main agent / lead:** ask you — continue (runs, count resets) / try a different approach (model told it's stuck) / stop (final report). Enter alone means stop.
  - **workers / subagents:** stopped and asked for a final report marked `[loop detected]`; nothing found is lost.
- One `LoopGuard` per agent run, so each worker has its own.
- Remaining calls in a stopped reply get "Not run" answers (providers reject unanswered tool calls).

### No result caching (deliberately)
Caching repeated read-only results was discussed at length and **rejected for now**:
- Which tools are safe to cache depends on intent (a polling agent needs fresh news), on freshness (files change), and on tools we don't control (1,000 MCP tools).
- Notes give the model the signal without ever serving stale data, and work on every tool with zero configuration.
- If added later, caching would be per tool *category* (read-only + TTL / until-changed), opt-in, exact-match only, scoped per agent run — never by guessing from names. See [15](15-roadmap.md).

### Denied calls don't count
A call you denied never ran, so it isn't recorded.

## Optimisations done

- Works on any tool, including unknown MCP tools, with no setup.
- Repeated *errors* count too (the same bad call returning the same error), so malformed-call loops are caught.
- Escalation reuses the final-report mechanism, so a stopped agent still delivers its findings.

## Known limitations

- Only **exact** argument matches count; near-repeats ("AI agents news" vs. "latest AI agents news") don't.
- No "no progress" detection across *different* calls (A, B, A, B ping-pong; the same error from different calls).
- Repetitive *reasoning text* isn't detected.
- Repeated tools still run (cost and time are paid).

## Future work

- Near-repeat detection (normalised arguments + similarity) that counts toward loops but never serves results.
- Ping-pong and repeated-error detection.
- Detect degenerate repeated lines within a reply and near-identical replies across turns.
- Optional per-category result cache (see above).
- Per-send budgets (tokens, cost, time) as a second safety net.
