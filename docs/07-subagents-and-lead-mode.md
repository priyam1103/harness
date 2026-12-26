# 07 — Subagents and lead mode

**Code:** [`src/harness/subagent.py`](../src/harness/subagent.py), [`src/harness/lead.py`](../src/harness/lead.py), [`src/harness/graph.py`](../src/harness/graph.py)

## Context

Some jobs have independent parts (research three topics). The goal: let the model use multiple agents, in parallel, and compare quality against a single agent.

## How it evolved

### Step 1 — `task` subagents (single mode, still current)
A `task(description, prompt, time_limit_s)` tool starts a subagent with a **fresh context**: it sees only the prompt, does the job with the normal tools, and returns a short report. Its full transcript is attached to the tool result (`artifact`) for the log and cost — never sent to the parent model.
- Subagents can't start subagents (no recursion).
- They run **one at a time** (parallel prompts would garble the terminal at the time).
- Starting a subagent doesn't ask for approval; its own tool calls do.

### Step 2 — a fixed orchestrator pipeline (replaced)
`HARNESS_MODE=orchestrate` built a LangGraph map-reduce: **planner** (structured output: 0–4 subtasks) → **workers in parallel** via LangGraph `Send` → **synthesizer**.
- **Rejected alternative — model-driven `task` batching:** small models rarely split work or batch calls, so it would mostly measure instruction-following.
- **What a real comparison showed:** on a news prompt the pipeline used 25 requests / 84k tokens vs. single mode's 6 / 23k, and 2 of 3 workers hit their turn limit and lost their work. The planner over-scoped worker prompts. Fixes: final report at limits, narrower planner rules, batching and a 2-search guideline for workers → the rerun used 11 requests / 19k tokens, all workers finished.
- **Its flaw:** a fixed pipeline can't react — a failed or weak worker could only be reported, not fixed.

### Step 3 — the lead agent (current orchestrate mode)
A **lead agent** — the same supervised agent loop, with management tools — replaces planner, fan-out and synthesizer:
- **Works itself or delegates:** it has all the normal tools and decides when delegating pays off. Verified: small questions answered directly (1–4s); the news prompt delegated to 3 parallel workers.
- **`delegate(tasks)`:** up to `MAX_WORKERS` (4) workers in parallel (`asyncio.gather`), each under the supervisor with a time limit; returns every report labelled `[w1]`, `[w2]`, ….
- **`revise(worker_id, feedback)`:** continues that worker's own conversation with your feedback, keeping everything it already found.
- **At most `MAX_REVIEW_ROUNDS` (3)** rounds of delegate/revise per request; a 4th is refused with "write your final answer from what you have".
- **The lead writes the final answer** — there is no separate synthesizer.
- **Why:** the "parent decides" principle — infrastructure failures are retried mechanically by the supervisor, but *task* failures (weak, incomplete, impossible) need judgment, and only the parent has the goal, the other results and the budget.

## Decisions within lead mode

- **Parallelism through one batch call:** the agent loop runs separate tool calls sequentially, so parallel work goes through one `delegate` call with a list.
- **Lead tools are built per request** so worker ids and the round count reset.
- **Revise logs only new work:** the artifact for a revision contains just the feedback and new messages, so cost and logs don't double count.
- **Waiting on workers isn't stuck:** found in a real run — the watchdog saw the lead making no steps while workers ran and would have cancelled it (and every worker) after 90s. `delegate`, `revise` and `task` are now marked as waiting.
- **Mode name kept as `orchestrate`** so existing `.env` files keep working.

## Optimisations done

- Delegation only when it pays (the lead answers small requests itself).
- Parallel workers, each supervised (checkpoints, recovery, time limits).
- Revise reuses the worker's conversation (and its cache prefix) instead of starting over.
- Hard round cap prevents endless review cycles.

## Known limitations

- Prompt rules are suggestions: workers ignored "at most 2 searches" (one ran 7); the lead raised the cap when the user asked for depth.
- Workers use stale dates in queries ("July 2025") — the model's knowledge cutoff; today's date isn't in the prompts.
- The lead's context grows with every report.
- Single mode's `task` subagents still run one at a time.
- On local Ollama, workers queue unless `OLLAMA_NUM_PARALLEL` is raised (measured: 3 parallel requests took 3× one).
- `revise` brings back the whole worker transcript (see [09](09-context-caching-and-cost.md)).

## Future work

- Enforce per-worker search/tool budgets in code, not just in prompts.
- Put today's date in the system prompts.
- `revise(..., fresh=True)` for a clean second attempt.
- Optional model consultation on events (e.g. "worker hit its time limit while still progressing: extend or stop?").
- A `compare` script: same prompt in both modes, side-by-side time, tokens, cost.
