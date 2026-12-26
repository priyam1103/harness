# 03 — Guardrails and human-in-the-loop

**Code:** [`src/harness/guardrail.py`](../src/harness/guardrail.py), [`src/harness/registry.py`](../src/harness/registry.py) (`needs_approval`), [`src/harness/tools.py`](../src/harness/tools.py) (`ask_user`), [`src/harness/agent.py`](../src/harness/agent.py)

## Context

A real session log showed the agent deleting a file the moment it was asked, with no confirmation. Guardrails were needed: the human approves actions, can be asked questions, and the agent can't run forever.

## Decisions

### Approval before acting, with the reason shown
Before a tool that needs approval runs, Harness prints the model's one-sentence reason, the call, and asks `Allow? [y/N]`. Anything but `y`/`yes` (including just Enter) denies; the model gets "User denied permission for this action."

- **Which tools ask** is the tool's `needs_approval` rule in the registry. Today: the write tools ask; reads, `web_search`, skills, `ask_user` and agent-starting tools don't (agents' own tool calls still ask). Unknown/MCP tools ask by default.
- **Rejected — LangChain `HumanInTheLoopMiddleware`:** the documented approach, but it only attaches to `create_agent`. Its `approve / edit / reject / respond` decisions informed our design.
- **Rejected — LangGraph `interrupt()`:** resuming restarts the whole node (see [01](01-agent-loop.md)).

### `ask_user`: the model asks *you*
A tool taking `question` and `options`; it prints numbered options, accepts a number or free text, and returns your answer as the tool result — the loop continues mid-task. Matches the `respond` decision in LangChain's HITL docs and Claude Code's ask-the-user tool.
- Only the main agent and the lead get it (workers report back to their parent instead).
- Accepts `options` as a list **or** a numbered dict (gemma sends dicts).
- Tested on 4 runs: asked in 3, skipped in 1.

### Turn limits
`MAX_TURNS` (15) per request, `SUBAGENT_MAX_TURNS` (8) per worker; hitting one asks for a final report ([01](01-agent-loop.md)).

### Terminal input safety
- **Type-ahead flush:** an extra Enter pressed while the model was thinking used to answer the next `Allow?` prompt as "no" (and the real `y` became a chat message). Before every prompt, pending input is flushed (`termios.tcflush`, only on a real terminal).
- **One prompt at a time:** with parallel workers, prompts are serialised with an `asyncio.Lock` and tagged with the worker's name.
- **Prompts run in a thread** (`asyncio.to_thread`), so other workers keep running while you answer.
- **Waiting isn't stuck:** time spent at a prompt (or in `ask_user`) is marked so the watchdog never cancels an agent that's waiting for you.

### Loop escalation asks you
When LoopGuard detects a 4th identical call ([04](04-loop-detection.md)), the main agent/lead asks: continue / try a different approach / stop.

## Optimisations done

- One source of truth for approval (the registry), replacing the `INTERRUPT_ON` table.
- Prompts never garble with parallel workers, never block other workers, and never count toward stall detection.
- Denials and answers flow back as tool results, so the model adapts.

## Known limitations

- Ctrl+C while an `Allow?` prompt is showing cancels the request but leaves that prompt waiting for a keypress (the input thread can't be interrupted).
- No "edit the arguments" option (only allow/deny).
- No allow-list memory ("always allow `write_file` this session").
- File tools aren't restricted to the project folder.
- Small models misjudge *when* to call `ask_user` (too often or not at all).

## Future work

- `edit` decision: change a tool call's arguments before allowing it.
- Session-level "always allow" per tool.
- Restrict file tools to the working folder (reject `../` and absolute paths outside it).
- Prompt-injection defence: mark tool output as untrusted data in the system prompt.
- Always-ask for high-stakes actions even when a tool is normally auto-approved.
