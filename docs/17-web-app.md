# 17 — Web app (Streamlit)

**Code:** [`src/harness/ui.py`](../src/harness/ui.py), [`src/harness/engine.py`](../src/harness/engine.py), [`src/harness/interaction.py`](../src/harness/interaction.py), [`src/harness/ui_launch.py`](../src/harness/ui_launch.py), [`.streamlit/config.toml`](../.streamlit/config.toml)

## Context

A proper chat application for the harness: charts, and — like Claude — the agents working under each chat visible on the left.

## Decisions

### Layout: one tree, two kinds of windows
- **The sidebar is a single tree:** every chat, with its agents always listed underneath (not a separate "agents in this chat" section).
- **Clicking a chat** opens the main thread window; **clicking an agent** opens that agent's own window (its task, tool calls, messages, steps, tokens, cost).
- **Approvals and questions appear in both** the agent's window and the chat's window; answering in either clears both. A waiting agent gets a hand icon in the tree.
- **Usage** is a collapsible panel at the top of the chat window (context, tokens, cost, cache hit, tokens per request), not a third column, so the chat keeps its width.
- **Model and mode are chosen per chat** in the New chat dialog. The model list is every OpenRouter model with tool calling (439 of 496 at the time), newest first and searchable, with price and context size, plus local Ollama models.

### Requests run on a background loop
Streamlit reruns the whole script on every click; a request can run for minutes. `Engine` owns one asyncio loop in a daemon thread; the UI starts, stops and answers, and reads state.
- **The thread store is the UI's data source:** the tree is the store's folders; windows render the thread and agent records (saved after every step). The supervisor's live statuses (`live_status`) add "running `web_search` for 12s".
- **Live refresh** with `st.fragment(run_every=1.5)`; when the tree's content changes, the fragment triggers one full rerun so the sidebar updates. Full runs record the tree's state first — otherwise a refresh would rerun the page and close dialogs (a bug found while testing).

### Questions to the user are pluggable
`interaction.BACKEND`: `TerminalBackend` (`input()`, the default) or `UIBackend` (a pending `Prompt` the agent's worker thread waits on until a button answers it). `ask_permission`, `ask_loop` and `ask_user` all go through it. Stop releases a chat's pending prompts (approvals become denials).

### Per-chat context
Several chats can run at once, so "the current thread" is a context variable set per request (`store.use_thread`), inherited by every agent task and the threads prompts run in. Which agent is asking is another context variable (`interaction.CURRENT_AGENT`) set by the supervisor.

### Restarts
Chats reopen from `thread.json` (messages restored into chat memory). A chat or agent whose file says "running" but isn't running in this process is shown as interrupted.

## Issues found while testing, and their fixes

- **Import shadowing:** Streamlit puts the script's folder (`src/harness`) on the import path, so `import mcp` inside libraries found Harness's own `mcp.py`. `ui.py` removes that folder from the path before importing anything.
- **Module reloading split the engine's state:** Streamlit's file watcher reloads project modules when files change; a running engine kept the old `store` while new code imported a fresh one, so a prompt was filed under a new, empty chat. The app runs with `fileWatcherType = "none"` (restart to pick up code changes), and `interaction` imports `store` once at the top.
- **Dialogs closing on open:** see live refresh above.

## Verified

Lead-mode chat on local gemma4: delegate to 2 workers → both asked to `create_file` → the card appeared in the chat window and in w1's window with w1 marked "needs you" in the tree → one approved from w1's window, one from the chat → files written, workers and chat marked done, usage panel populated. After a restart, the chat reopened and stale chats showed as interrupted.

## Known limitations

- Model replies aren't streamed token by token (they appear per step).
- One server process: chats run inside the Streamlit process; stopping the server interrupts them (they show as interrupted and can be continued).
- No authentication; it's a local app.
- The page refreshes on a timer rather than via push events.

## Future work

- Stream tokens into the open window.
- Per-chat model/mode change after creation; delete/rename chats.
- Show the thread's tool timeline and a cost-over-time chart.
- Push updates (websocket events) instead of polling.
