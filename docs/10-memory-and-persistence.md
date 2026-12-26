# 10 — Memory and persistence

**Code:** [`src/harness/graph.py`](../src/harness/graph.py), [`src/harness/main.py`](../src/harness/main.py), [`src/harness/supervisor.py`](../src/harness/supervisor.py)

## Context

The first requirement was "state-based chat history, no DB yet". Later, agents needed saved state for recovery, and sessions needed a record you can read.

## Decisions

### Chat memory: LangGraph's `InMemorySaver`
- `MessagesState` + a checkpointer; each prompt is a separate `graph.ainvoke` with only the new message; the checkpointer restores the rest, keyed by `thread_id` (`"terminal"`).
- **Where it lives:** in RAM, inside the process — three dictionaries (`storage`: checkpoints per thread; `blobs`: the message list, msgpack-serialised and versioned; `writes`: results of steps in progress). Verified: a two-turn chat produced 6 checkpoints (one per step).
- **Gone on exit**, by design ("no DB yet").
- Keeps every version and every step, so memory grows over a long session.

### Session logs: a readable record, separate from memory
`logs/session-<timestamp>.log` per run: header (model, mode), every message (`pretty_repr`), each request's usage line, and every subagent/worker transcript inline. Written after each turn (so a crash keeps earlier turns). Created in the folder you run `harness` from; git-ignored.
- Harness never reads logs back — pointing the model at an old log works but costs a lot of context; it's not a resume feature.

### Agent checkpoints: for recovery
`.harness/checkpoints/<session>/<agent>.json` — see [08](08-supervisor-and-resilience.md). Same message format as memory, one file per agent run.

## Optimisations done

- Per-thread memory with zero setup.
- Logs written incrementally; subagent work visible.
- Checkpoints written atomically.

## Known limitations

- No resume across restarts.
- A cancelled or failed-at-the-graph-level request isn't kept in memory (LangGraph only saves state when a node finishes).
- Memory and checkpoints grow without cleanup.

## Future work

- Swap `InMemorySaver` for `SqliteSaver` (`langgraph-checkpoint-sqlite`) or Postgres; add `harness --resume <id>`. The rest of Harness doesn't change.
- Resume an interrupted orchestration from the agent checkpoints.
- Retention policy for logs and checkpoints.
- Optional long-term memory (facts across sessions) — not designed yet.
