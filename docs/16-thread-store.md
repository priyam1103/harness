# 16 — Thread store: threads, subagent records, cancel-and-continue

**Code:** [`src/harness/store.py`](../src/harness/store.py), [`src/harness/threadtools.py`](../src/harness/threadtools.py), [`src/harness/supervisor.py`](../src/harness/supervisor.py), [`src/harness/main.py`](../src/harness/main.py) (`keep_interrupted_work`)

## Context

A real run: the lead ran two rounds of four workers on a book-report request; the request was cancelled; the user asked "what happened?" — and the lead **started everything over**. Two causes:

1. **LangGraph only saves a node's output when the node finishes.** The user's message was saved when the run started, but none of the lead's work. The next request saw an unanswered question.
2. **Workers weren't linked to anything.** Their checkpoint files sat side by side with no parent, round, or status, and the lead's list of workers lived only in memory for that one request.

## Decisions

### One chat = one thread; every message is a request in it
Like a chat UI: "New Chat" creates a thread (in the terminal: starting `harness`), and every message is a request in that thread — not a record of its own.

### A file-based store: one file per thread, one per subagent
```
.harness/threads/<thread-id>.json      the chat: main agent's / lead's whole conversation, status, request count
.harness/threads/<thread-id>/w1.json   a subagent: parent, request, round, title, task, status, steps, waiting_on, messages
```
- **One file per subagent** (not everything in one manifest): parallel workers save at the same moment; separate files mean every file has exactly one writer — no locks, no lost updates.
- **The record *is* the checkpoint:** messages live in the same file as the facts, replacing the old `.harness/checkpoints/` files.
- **No separate index:** a thread's subagents are read from its folder and linked by `parent`/`thread_id`. A second list of statuses would eventually disagree with the files.
- **One main-agent record per thread, not per request:** the main agent is one agent continuing; per-request records would each repeat the whole conversation so far. Workers carry `request` and `round` instead.
- **Worker ids are unique per thread** (`w1`, `w2`, … across requests).
- **The thread id is the LangGraph `thread_id`** (it used to be the constant `"terminal"`), which is what a future `--resume <id>` needs.

### Statuses, including "interrupted"
`running` → `done` / `failed` / `time limit` / `turn limit` / `loop stopped`, derived from how the run ended. An agent cancelled from outside is saved as **`interrupted`**, with `waiting_on` (e.g. `Allow? create_file(path='r.md')`).

### Cancelled or failed requests keep their work
On Ctrl+C or a failed request, `main.py` copies the request's work from the thread file into the chat (`graph.aupdate_state(..., as_node="agent")`), answers any tool call that was still running (providers reject unanswered calls; an interrupted `delegate` is answered with "use list_agents / read_agent / resume_agent"), and adds a note: *"[Cancelled by the user after N step(s). The work done so far is above. Unfinished subagents: … Use list_agents / read_agent … resume_agent … instead of starting over.]"*. The work is also written to the session log (cancelled runs used to be missing from it).
- This applies to **every** chat, with or without subagents — a single agent cancelled after six tool calls no longer loses them.

### Read tools for the parent — only when there's something to read
- `list_agents()` — one or two lines per subagent.
- `read_agent(id, detail)` — `summary` → `steps` → `full` (paged): the parent chooses how deep to look.
- `resume_agent(id, note)` — continue a subagent from its record with an optional note and a fresh time budget.
- **Only given to the main agent / lead once the chat has at least one subagent.** Subagents are optional; a chat that never delegates never sees these tools. Adding them changes the cached prompt prefix once — acceptable because it happens once per chat, not every turn.
- **Workers can't read anything** (not even their parent): a focused context is their strength; the parent should write complete task prompts instead.
- **No "always check your workers" prompt rule:** the cancel note tells the parent when it's relevant.

### Summaries built in code, no model call
Status, steps, tool counts, files written (successful `create_file`/`write_file`), pending calls ("what it was doing"), and the last message's first line. Finished workers already wrote their own summary (the worker prompt asks for a final report). A model-written summary was rejected for now: it costs a request per worker per look and can invent details. Compaction / model summaries can come later.

## Verified

A real run (free Nemotron, lead mode): 3 parallel workers → Ctrl+C at ~45s → "continue". The lead called `list_agents`, then `resume_agent` on w1, w2 and w3; each continued from step 3 (keeping its earlier searches) and finished; the lead wrote the answer. Records show `parent=lead, request=1, round=1, status=done`; the thread shows 2 requests and the cancel note.

## Optimisations done

- Interrupted work is never lost from the conversation.
- Resuming continues from saved steps instead of redoing them (and keeps the cache prefix).
- Checking subagents costs a few hundred tokens (code summaries), not a model call each.
- Read tools cost nothing in chats that never delegate.

## Known limitations

- `resume_agent` takes one id, so resuming three workers runs them **one after another** (seen in the real run).
- The lead's round cap doesn't count `resume_agent`.
- Workers that were mid-run are only resumable through the parent (no automatic resume).
- Thread files and subagent files accumulate (no cleanup); no way yet to reopen an old thread.
- Live inspection while workers run isn't possible: the lead waits inside `delegate`.

## Future work

- `resume_agent` with a list of ids, run in parallel (or parallel tool execution in general — see [06](06-tool-execution.md)).
- `harness --resume <thread-id>` and `/new` for a fresh thread without restarting.
- Background delegation (`delegate(..., wait=False)`) so the lead can check workers live with these read tools.
- Optional model summary stored once when a worker ends interrupted; compaction of long records.
- Retention / cleanup of old threads.
