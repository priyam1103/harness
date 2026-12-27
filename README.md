# Harness

A terminal **agent harness** built from scratch on [LangChain](https://docs.langchain.com/oss/python/langchain/overview) and [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview).

You type a request; an agent loop calls a model, runs tools, and keeps going until the job is done — with guardrails, loop detection, subagents, a lead/worker orchestration mode, MCP servers, on-demand skills, a supervisor that recovers failed agents, and a tool layer with timeouts, retries and rate limits. It runs on local models (Ollama) or hosted ones (OpenRouter), and falls back to local when a hosted model fails.

It is built as a learning project: every piece is small, readable and explained. The reasoning behind each design choice is recorded in [`docs/`](docs/README.md).

---

## Contents

- [Quick start](#quick-start)
- [The web app](#the-web-app)
- [Configuration](#configuration)
- [Architecture](#architecture)
  - [The big picture](#the-big-picture)
  - [One request, step by step](#one-request-step-by-step)
  - [The agent loop](#the-agent-loop)
  - [Two modes: single and lead](#two-modes-single-and-lead)
  - [The tool layer](#the-tool-layer)
  - [The supervisor](#the-supervisor)
  - [Models and providers](#models-and-providers)
  - [Memory, the thread store and logs](#memory-the-thread-store-and-logs)
- [Project layout](#project-layout)
- [What you see in the terminal](#what-you-see-in-the-terminal)
- [Testing](#testing)
- [Design decisions and roadmap](#design-decisions-and-roadmap)

---

## Quick start

```bash
git clone https://github.com/priyam1103/harness.git
cd harness
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

**A model.** Either pull a local model with [Ollama](https://ollama.com) (it must support tool calling — e.g. `gemma4:12b`, `llama3.2:1b`):

```bash
ollama pull gemma4:12b
```

or put an [OpenRouter](https://openrouter.ai) key in a `.env` file in the project folder:

```
OPENROUTER_API_KEY=sk-or-...
```

**Run it:**

```bash
HARNESS_MODEL=ollama:gemma4:12b harness
```

```bash
HARNESS_MODEL=openrouter:nvidia/nemotron-3.5-lightning:free HARNESS_MODE=orchestrate harness
```

Type a request at `you>`. Type `/exit` (or press Ctrl+D) to quit. Ctrl+C while a request is running cancels just that request.

---

## The web app

A Streamlit chat app on the same harness — chats in a tree with their agents, live:

```bash
pip install -e ".[ui]"
harness-ui
```

Then open http://localhost:8501.

- **Sidebar = a tree.** **New chat** asks for a model (every OpenRouter model with tool calling, newest first and searchable, plus your local Ollama models) and a mode (single agent / lead with workers). Every chat is listed with **its agents underneath**, each with a live status: running, done, needs you, interrupted, failed.
- **Click a chat** to open the main thread: your messages, the agent's replies, and every tool call as an expandable block.
- **Click an agent** to open its own window: the task its parent gave it, its tool calls and messages, its steps, tokens and cost — updated live.
- **Approvals and questions are cards** with buttons, shown in the agent's window **and** in the chat's window; answer in either. An agent waiting for you gets a hand icon in the tree.
- **Usage panel** (collapsible) per chat: context fill, tokens, cost, cache hit rate, tokens per request.
- **Stop** cancels a running request and keeps its work (the same as Ctrl+C); "continue" picks up from there.
- **Old chats reopen** from the thread store, even after a restart.

How it works: requests run on a background asyncio loop (`engine.py`); the page refreshes itself every 1.5s by reading the thread store and the supervisor's live statuses; approvals and `ask_user` go through a pluggable prompt backend (`interaction.py`) — the terminal uses `input()`, the app shows cards. The terminal `harness` is unchanged.

> `web_search` drives your installed Google Chrome through Playwright. If you don't have Chrome, install Playwright's browser with `playwright install chromium` and change `channel="chrome"` in `src/harness/tools.py`.

---

## Configuration

Everything is set with environment variables (or lines in `.env`):

| Variable | Default | What it does |
|---|---|---|
| `HARNESS_MODEL` | `openrouter:deepseek/deepseek-v4.1-flash-1214` | The model: `ollama:<model>` or `openrouter:<model id>`. A name with no prefix means Ollama. |
| `HARNESS_MODE` | `single` | `single` = one agent (subagents run one at a time). `orchestrate` = a lead agent with parallel workers. |
| `HARNESS_FALLBACK` | `ollama:gemma4:12b` | The local model used when an OpenRouter model can't start or a call fails. Keep it an `ollama:` model. |
| `HARNESS_NUM_CTX` | `32768` | Ollama's context window in tokens (Ollama defaults to only 4,096 otherwise). |
| `OPENROUTER_API_KEY` | — | Needed for `openrouter:` models. Free models (ids ending in `:free`) work on a free account. |

Limits and policies live in two files:

- [`src/harness/guardrail.py`](src/harness/guardrail.py) — global limits: `MAX_TURNS` (15), `SUBAGENT_MAX_TURNS` (8), `MAX_WORKERS` (4), `MAX_REVIEW_ROUNDS` (3), `TOOL_MAX_ATTEMPTS` (3), rate-limit concurrency per service.
- [`src/harness/registry.py`](src/harness/registry.py) — per-tool rules (approval, timeout, retry safety, rate group, which agents get it), plus `TOOL_OVERRIDES` to change any tool's rules by name.

Optional files in the folder you run `harness` from:

- `mcp.json` — MCP servers to load, in the standard `{"mcpServers": {...}}` format.
- `skills/<name>/SKILL.md` — skills the agent can load when it needs them.

---

## Architecture

### The big picture

```mermaid
flowchart TB
    user([You, in the terminal]) --> main["main.py<br/>REPL · watchdog · logs · cost meter"]
    main --> grf["graph.py<br/>LangGraph graph + InMemorySaver<br/>(chat memory per thread)"]
    grf --> sup["supervisor.py — run_supervised<br/>saves to the thread store · recovery · time limits"]
    sup --> agentloop["agent.py — run_agent<br/>the while-True agent loop"]

    agentloop <--> model["models.py<br/>OpenRouter / Ollama<br/>+ local fallback"]
    agentloop --> lg["loopguard.py<br/>repeat detection"]
    agentloop --> gr["guardrail.py<br/>Allow? [y/N] · ask on loops"]
    agentloop --> tc["toolcall.py<br/>rate limits · timeouts · retries"]

    tc --> reg[("registry.py<br/>one ToolSpec per tool")]
    reg --- builtin["tools.py<br/>files · web_search · ask_user"]
    reg --- skills["skills.py<br/>load_skill"]
    reg --- mcp["mcp.py<br/>MCP server tools"]
    reg --- agents["subagent.py · lead.py<br/>task · delegate · revise"]

    agents -. start more supervised agents .-> sup
```

Reading it top to bottom:

1. **`main.py`** reads your prompt, starts a **watchdog** for the request, runs the graph, then prints the answer, the context/token meter and the cost, and writes the session log.
2. **`graph.py`** is a one-node LangGraph graph. Its **checkpointer** (`InMemorySaver`) is what gives the chat memory: each prompt is a new graph run, and the saved state brings back the earlier messages.
3. **`supervisor.py`** wraps every agent (the main agent, the lead, and every worker/subagent): it saves the agent's messages to the thread store after every step, restarts it from the savpoint if it fails, and enforces time limits.
4. **`agent.py`** is the agent loop itself — call the model, run the tools it asks for, repeat until it answers without asking for tools.
5. Around the loop: **models** (with fallback), **LoopGuard** (catches repetition), **guardrails** (your approval), and the **tool layer** (rate limits, timeouts, retries), which reads every tool's rules from the **registry**.
6. Some tools start more agents (`task`, `delegate`, `revise`) — those agents go back through the supervisor, so they get the same protection.

### One request, step by step

```mermaid
sequenceDiagram
    autonumber
    participant U as You
    participant M as main.py
    participant G as Graph (+ memory)
    participant S as Supervisor
    participant A as Agent loop
    participant L as Model
    participant T as Tool layer

    U->>M: prompt
    M->>M: start watchdog (every 30s)
    M->>G: ainvoke(new message, thread "terminal")
    G->>G: load earlier messages (InMemorySaver)
    G->>S: run_supervised(history)
    S->>A: run_agent(messages, tools for this role)
    loop until the model answers without tools
        A->>L: system prompt + whole conversation
        L-->>A: reply (text and/or tool calls)
        A->>A: save checkpoint
        A->>T: each tool call (checks, approval, run)
        T-->>A: result or clear error
        A->>A: save checkpoint
    end
    A-->>S: new messages
    S-->>G: transcript (or "[agent failed]" + partial work)
    G->>G: save state
    G-->>M: result
    M-->>U: answer · context/tokens · time · cost
    M->>M: write session log
```

### The agent loop

[`src/harness/agent.py`](src/harness/agent.py) — `run_agent()` — is a plain `while True` loop:

```mermaid
flowchart TD
    turn([start turn]) --> limits{"turn limit or<br/>time limit reached?"}
    limits -- yes --> report["one last call:<br/>'stop and write your final report'"] --> done([return])
    limits -- no --> callmodel["call the model with<br/>system prompt + whole conversation"]
    callmodel --> save1[save checkpoint]
    save1 --> tc{"tool calls<br/>in the reply?"}
    tc -- no --> done
    tc -- yes --> each["for each tool call"]
    each --> bad{"invalid JSON or<br/>unknown tool?"}
    bad -- yes --> err1["error back to the model<br/>(it can fix and resend)"]
    bad -- no --> loop4{"LoopGuard: 4th repeat<br/>with the same result?"}
    loop4 -- yes --> esc["escalate: ask you (main/lead)<br/>or stop with a report (workers)"]
    loop4 -- no --> ok{"needs approval?"}
    ok -- yes --> ask["Allow? [y/N]"] --> run
    ok -- no --> run["call_tool():<br/>rate limit · timeout · retries"]
    run --> notes["LoopGuard adds a note if it's a repeat"]
    err1 --> save2[save checkpoint]
    notes --> save2
    save2 --> turn
```

Key points:

- **The model decides when it's done**: a reply with no tool calls is the final answer.
- **Every turn sends the whole conversation** (system prompt first, history only ever appended). That keeps the start of every request identical, which is what lets providers' **prompt caching** work — in a real DeepSeek session ~73% of input tokens came from cache with no caching code in Harness.
- **Limits end the loop gracefully**: hitting `MAX_TURNS`, an agent's time limit, or a loop stop triggers *one more* model call asking for a final report, so the work done so far is never thrown away.
- **Before each tool call** the model is asked to write one sentence saying what it will do and why, which is printed before the permission prompt.
- **Malformed tool calls** (arguments that aren't valid JSON, tools that don't exist) get a clear error result instead of silently ending the turn.

### Two modes: single and lead

Both modes use the same supervised agent node; they differ only in **which tools and which system prompt** the agent gets (from the registry, by role).

**Single mode** (`HARNESS_MODE=single`): one agent with all the normal tools plus `task`, which starts a subagent (one at a time) with a fresh context and returns its report.

**Lead mode** (`HARNESS_MODE=orchestrate`): a **lead agent** that can do work itself *or* manage a team:

```mermaid
flowchart LR
    you([You]) --> lead{{"Lead agent<br/>works itself or delegates<br/>reviews · writes the final answer"}}
    lead -- "delegate([a, b, c])" --> w1["worker w1"]
    lead -- " " --> w2["worker w2"]
    lead -- " " --> w3["worker w3"]
    w1 & w2 & w3 -- "all reports at once" --> lead
    lead -- "revise(w2, 'add sources')<br/>continues w2's own conversation" --> w2
    lead -- "final answer" --> you
```

- **`delegate(tasks)`** runs up to `MAX_WORKERS` (4) workers **in parallel** (`asyncio.gather`), each under the supervisor with its own time limit, and returns every report labelled `[w1]`, `[w2]`, ….
- **`revise(worker_id, feedback)`** sends one worker back with feedback; it **continues that worker's own conversation**, so it keeps everything it already found.
- The lead decides **when to delegate** (independent or big parts) and when to just do the job itself (small or single-step requests). It can also `ask_user` when unsure.
- It gets at most **`MAX_REVIEW_ROUNDS` (3)** rounds of `delegate`/`revise` per request, then must answer.
- **The lead writes the final answer itself** — there is no separate synthesizer step.

Which agent gets which tools (from the registry's `roles`):

| Role | Tools |
|---|---|
| `main` (single mode) | file tools, `web_search`, `load_skill`, MCP tools, `ask_user`, `task` (+ `list_agents`, `read_agent`, `resume_agent` once the chat has subagents) |
| `lead` (lead mode) | file tools, `web_search`, `load_skill`, MCP tools, `ask_user`, `delegate`, `revise` (+ `list_agents`, `read_agent`, `resume_agent` once the chat has subagents) |
| `worker` (workers and subagents) | file tools, `web_search`, `load_skill`, MCP tools — no `ask_user`, no way to start more agents |

### The tool layer

Two layers per tool:

- **Definition** (what the model sees): name, description and argument schema — built by LangChain's `@tool` from the function signature and docstring; MCP tools bring their own.
- **Registry entry** (what the harness uses) — [`src/harness/registry.py`](src/harness/registry.py):

```python
ToolSpec(name, tool, source, read_only, needs_approval, timeout, waits, rate_group, roles)
```

| Tool | read-only (retryable) | asks approval | timeout | rate group | roles |
|---|---|---|---|---|---|
| `read_file`, `list_files` | ✅ | no | 10s | — | all |
| `write_file`, `create_file`, `delete_file` | ❌ | **yes** | 10s | — | all |
| `web_search` | ✅ | no | 30s | `bing` | all |
| `load_skill` | ✅ | no | 10s | — | all |
| `ask_user` | ❌ | no | none (waits on you) | — | main, lead |
| `task` | ❌ | no | none (waits on a subagent) | — | main |
| `delegate`, `revise` | ❌ | no | none (waits on workers) | — | lead |
| `list_agents`, `read_agent` | ✅ | no | 10s | — | main, lead (only once the chat has subagents) |
| `resume_agent` | ❌ | no | none (waits on the subagent) | — | main, lead (only once the chat has subagents) |
| MCP tools | from the server's `readOnlyHint` / `idempotentHint` | yes | 60s | the server's name | all |
| anything unknown | ❌ | yes | 60s | — | — |

Rules come from the tool's own registration, an MCP server's hints, or `TOOL_OVERRIDES` — **never from guessing by name**. An MCP tool can't silently replace a built-in tool with the same name.

Every tool call goes through [`src/harness/toolcall.py`](src/harness/toolcall.py) — `call_tool()`:

```mermaid
flowchart TD
    in([tool call]) --> paused{"its service paused<br/>by a rate limit?"}
    paused -- "longer than the agent has left" --> fast["error: 'rate-limited for ~40s,<br/>continue with other work'"]
    paused -- "short" --> wait["wait it out (⏳)"] --> slot
    paused -- no --> slot["take a slot<br/>(cap on simultaneous calls per service)"]
    slot --> run["run with a timeout<br/>(the tool's own, never more than the agent has left)"]
    run -- success --> out([result, + 'succeeded on attempt N' if it retried])
    run -- error --> kind{"what kind?"}
    kind -- "permanent<br/>(file missing, bad args)" --> perm([error to the model now])
    kind -- "429 rate limit" --> pause["pause the whole service<br/>for every agent"] --> retry
    kind -- "temporary / timeout" --> safe{"read-only tool?"}
    safe -- yes --> retry{"attempts left?"}
    retry -- yes --> backoff["wait 1s, 2s (+ jitter)"] --> paused
    retry -- no --> summary([error: 'failed after 3 attempts: ...<br/>try a different approach'])
    safe -- no --> unknown([error: 'may or may not have happened —<br/>check before retrying'])
```

- **Writes are never retried automatically** — a write that timed out may have happened.
- **Rate limits belong to the service, not the tool**: every tool of one MCP server shares one group; one shared limiter serves all agents, so parallel workers don't hammer the same API.
- **The model only hears about a failure after retries are exhausted**, with a message that says what was called, what went wrong, what was tried, and what to do next.

**LoopGuard** ([`src/harness/loopguard.py`](src/harness/loopguard.py)) watches for the same tool called with the same arguments returning the same result: the 2nd and 3rd repeat get a note added to the result, the 4th **escalates** — the main agent/lead asks you (continue / try a different approach / stop), workers are stopped and asked for a final report. A *different* result resets the count, so polling and real progress are never flagged.

### The supervisor

[`src/harness/supervisor.py`](src/harness/supervisor.py) — `run_supervised()` wraps every agent:

```mermaid
stateDiagram-v2
    [*] --> Running: start (from the task or the latest checkpoint)
    Running --> Running: each step saves a checkpoint
    Running --> Done: answered
    Running --> Failed: exception, hard time limit, or no progress for 90s
    Failed --> Running: recover from checkpoint (up to 2 times)
    Failed --> GaveUp: recoveries used up
    GaveUp --> [*]: worker failed report + partial work
    Done --> [*]
```

- **Saved every step**: after every model reply and tool result, the agent's whole message list is written to its record in the thread store — the chat's `thread.json` for the main agent/lead, its own file for each subagent (write-to-temp-then-rename, so a crash never leaves half a file). See [the thread store](#memory-the-thread-store-and-logs).
- **Recovery**: a failed agent is restarted **with its saved messages**, so it continues rather than starting over. Tool calls interrupted mid-run get an explanation ("call it again" for read-only tools, "may or may not have happened, check first" for anything else).
- **Time limits**: the lead (per subtask) or the main agent (per `task`) chooses a limit between 30 and 600s (default 120s). Past it, the agent is asked for a final report; 60s later, a stuck step is cancelled.
- **Watchdog**: every 30s it prints what every agent is doing (`w1 …: step 3/8 · 40s/120s · running web_search 12s`) and cancels agents with no progress for 90s so they recover. Waiting for you, or for workers/subagents, never counts as stuck.
- **No single failure takes down the session**: a failed worker becomes a failure report while the others continue; the main agent and lead are supervised too; Ctrl+C cancels only the current request; a broken MCP server is skipped at startup.

### Models and providers

[`src/harness/models.py`](src/harness/models.py) — the only file that knows about providers:

- `load_model("provider:model")` builds the model with LangChain's `init_chat_model` — `ollama:` or `openrouter:`.
- The rest of Harness only uses three methods (`bind_tools`, `ainvoke`, `with_structured_output`) and standard message fields, so it doesn't care which provider is behind it.
- **`FallbackModel`** wraps an OpenRouter model with a local Ollama fallback: if OpenRouter can't start (no key, unknown model, offline), Harness runs on Ollama; if a single call fails (rate limit, outage), that call is answered by Ollama and the next one tries OpenRouter again.
- The **context window** comes from OpenRouter's public model list for hosted models, and `HARNESS_NUM_CTX` for Ollama.

### Memory, the thread store and logs

**One chat = one thread.** Starting `harness` creates a thread; every message you send is a request in it. The thread store is a small file-based database:

```
.harness/threads/
    20261227-1015.json        the chat: the main agent's / lead's whole conversation, its status, request count
    20261227-1015/
        w1.json               a subagent: parent, request, round, title, task, status, steps, waiting_on, its messages
        w2.json
```

```mermaid
flowchart LR
    main[main.py] -- "creates the thread,<br/>sets each request's status" --> thread[("thread.json")]
    sup[Supervisor] -- "saves the lead's steps" --> thread
    sup -- "saves each worker's steps" --> files[("w1.json · w2.json · …")]
    lead{{"Lead / main agent"}} -. "list_agents · read_agent · resume_agent" .-> files
```

- **Every file has one writer** (the supervisor, on behalf of that agent), so parallel workers never collide. A thread's subagents are read from its folder; there's no separate index to go stale.
- **Statuses:** `running`, `done`, `interrupted`, `failed`, `time limit`, `turn limit`, `loop stopped`. An agent cancelled mid-run is saved as `interrupted`, with what it was waiting on.
- **Cancelled or failed requests keep their work.** LangGraph only saves a step when it finishes, so Harness copies the interrupted request's work from the thread file back into the chat, with a note: *"[Cancelled by the user after 1 step(s). The work done so far is above. Unfinished subagents: w1, w2, w3. Use list_agents / read_agent … resume_agent …]"*. "continue" then picks up instead of starting over.
- **The main agent / lead can look into its subagents** — only once the chat has at least one:
  - `list_agents()` — one or two lines per subagent: status, steps, tools used, files written, and its report's first line (or what an unfinished one was doing).
  - `read_agent(id, detail)` — `summary` · `steps` (every tool call with a result preview) · `full` (the raw conversation, paged).
  - `resume_agent(id, note)` — continue a subagent from where it stopped, keeping everything it did.
  - Summaries are built from the records in code — no extra model call.
- Workers have no read tools.

| What | Where | Lifetime | Used for |
|---|---|---|---|
| Chat memory | RAM (`InMemorySaver`, thread id = the thread's id) | until you exit | what's sent to the model each turn |
| Thread store | `.harness/threads/` | kept | recovery, cancel-and-continue, inspecting subagents |
| Session log | `logs/session-<timestamp>.log` | kept | reading what happened: every message, tool call, result, subagent transcript, and per-request token/cache/cost line (cancelled requests too) |

`logs/`, `.harness/` and `.env` are git-ignored.

---

## Project layout

```
src/harness/
  main.py         REPL: prompt loop, watchdog per request, Ctrl+C, meters, session log
  graph.py        LangGraph graph; picks tools + prompt by mode (single / lead)
  agent.py        run_agent: the agent loop, per-request usage line
  supervisor.py   run_supervised: saving every step, recovery, statuses, time limits, watchdog
  store.py        the thread store: thread.json + one file per subagent, code-built summaries
  threadtools.py  list_agents / read_agent / resume_agent
  interaction.py  where questions go: terminal input() or UI prompt cards
  engine.py       runs chats on a background loop for the web app
  ui.py           the Streamlit app (harness-ui)
  lead.py         lead mode: delegate / revise tools, lead prompt
  subagent.py     task tool (single-mode subagents), worker prompt
  toolcall.py     call_tool: rate limiter, timeouts, retries, error types
  registry.py     ToolSpec + ToolRegistry: every tool's rules
  tools.py        built-in tools: files, web_search, ask_user
  loopguard.py    repeat detection and escalation
  guardrail.py    global limits, approval prompt, loop prompt
  models.py       providers, fallback, context window
  mcp.py          loads MCP servers from mcp.json
  skills.py       load_skill: on-demand SKILL.md instructions
skills/           example skills (meeting-notes, python-script, report-writing, trip-planning)
tests/            61 tests (fake models; no network needed except the MCP test's local server)
docs/             design decisions, optimisations and roadmap, one file per topic
```

---

## What you see in the terminal

```
you> Search the web for the latest news on AI agents and electric cars.

ai> I'll split this into two research jobs.

● delegate(tasks=[...])
● round 1: 2 worker(s)
  - w1 AI agents news (120s)
  - w2 Electric cars news (120s)
  ↳ [w1 AI agents news] ● web_search(query='latest AI agents news')
  ↳ [w2 Electric cars news] ● web_search(query='latest electric car news')
  ↳ [w1 AI agents news] [request: model … · in 918 · cache read 0 / write 0 · out 93 · cost $0.000127]
⏱ 30s · lead: step 1/15 · 30s · running delegate 28s (waiting) · w1 …: step 3/8 · 23s/120s · …

ai> **AI agents** …

[context 6,295 / 1,048,576 tokens (1%) · session 23,321 tokens]
[time 30.0s · cost this send $0.001143 · session $0.001143]
```

- `● tool(args)` — a tool call; `⎿` its result; `Allow? [y/N]` — your approval.
- `↳ [name]` — lines from a worker or subagent.
- `[request: …]` — every model call: model, input tokens, cache read/write, output (and reasoning) tokens, cost.
- `⚠` — a repeat note, a retry, or a recovery; `⏳` — waiting out a rate limit; `⏱` — the watchdog.
- `[context …]` — how full the main agent's context is; `[time … cost …]` — this request and the whole session.

---

## Testing

```bash
pytest
```

61 tests cover the loop, memory, tool calls, LoopGuard, malformed calls, the supervisor (recovery, time limits, watchdog), the thread store (linked records, statuses, cancel-and-keep, summaries, resume), lead mode (parallel workers, revise, round cap), the web app's plumbing (UI prompts, per-chat context, the engine), the tool layer (retries, timeouts, writes, rate limits, concurrency) and the registry. They use fake models, so they run in a few seconds without any API key.

---

## Design decisions and roadmap

Every decision — what was built, the alternatives considered, the optimisations done and what's left — is recorded per topic in **[docs/](docs/README.md)**.
