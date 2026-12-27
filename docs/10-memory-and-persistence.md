# 10 — Memory and persistence

**Code:** [`src/harness/graph.py`](../src/harness/graph.py), [`src/harness/main.py`](../src/harness/main.py), [`src/harness/supervisor.py`](../src/harness/supervisor.py)

## Context

The first requirement was "state-based chat history, no DB yet". Later, agents needed saved state for recovery, and sessions needed a record you can read.

## Decisions

### Chat memory: LangGraph's `InMemorySaver`
- `MessagesState` + a checkpointer; each prompt is a separate `graph.ainvoke` with only the new message; the checkpointer restores the rest, keyed by `thread_id` (the thread's id from the store; it used to be the constant `"terminal"`).
- **Where it lives:** in RAM, inside the process — three dictionaries (`storage`: checkpoints per thread; `blobs`: the message list, msgpack-serialised and versioned; `writes`: results of steps in progress). Verified: a two-turn chat produced 6 checkpoints (one per step).
- **Gone on exit**, by design ("no DB yet").
- Keeps every version and every step, so memory grows over a long session.

### Session logs: a readable record, separate from memory
`logs/session-<timestamp>.log` per run: header (model, mode), every message (`pretty_repr`), each request's usage line, and every subagent/worker transcript inline. Written after each turn (so a crash keeps earlier turns). Created in the folder you run `harness` from; git-ignored.
- Harness never reads logs back — pointing the model at an old log works but costs a lot of context; it's not a resume feature.

### The thread store: threads and subagent records
`.harness/threads/<thread-id>.json` (the chat) and `.harness/threads/<thread-id>/<agent>.json` (each subagent, linked by parent). Doubles as the recovery checkpoint, keeps interrupted work, and backs `list_agents` / `read_agent` / `resume_agent`. See [16](16-thread-store.md).

## Optimisations done

- Per-thread memory with zero setup.
- Logs written incrementally; subagent work visible.
- Checkpoints written atomically.

## Known limitations

- No resume across restarts.
- LangGraph only saves state when a node finishes; Harness compensates for cancelled/failed requests by copying their work back from the thread store ([16](16-thread-store.md)).
- Memory and checkpoints grow without cleanup.

## Future work

- Swap `InMemorySaver` for `SqliteSaver` (`langgraph-checkpoint-sqlite`) or Postgres; add `harness --resume <id>`. The rest of Harness doesn't change.
- Resume an interrupted orchestration from the agent checkpoints.
- Retention policy for logs and checkpoints.
- Optional long-term memory (facts across sessions) — not designed yet.
