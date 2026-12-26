# 01 — Agent loop

**Code:** [`src/harness/agent.py`](../src/harness/agent.py) (`run_agent`), [`src/harness/graph.py`](../src/harness/graph.py), [`src/harness/main.py`](../src/harness/main.py)

## Context

The project started as "type a prompt, get a response" with chat history, then had to become a real agent loop: call the model, run the tools it asks for, and keep going until it's done — like the loop inside Claude Code.

## Decisions

### A hand-written `while True` loop
`run_agent` is a plain loop: call the model → if the reply has tool calls, run them and loop → otherwise the reply is the final answer.

- **Why:** the loop is the heart of a harness; writing it ourselves keeps every step visible (approval, retries, loop detection, checkpoints all slot in as a few lines).
- **Rejected — LangChain `create_agent` + middleware:** it provides human-in-the-loop, summarisation and call limits out of the box, but the loop disappears inside it and every feature becomes middleware. Reconsidered explicitly when adding human-in-the-loop and again for orchestration; both times we kept the custom loop.
- **Rejected — LangGraph conditional edges (`agent → tools → agent`):** the idiomatic graph form. We kept the loop inside one node instead, so the code reads top to bottom.

### One LangGraph node, with a checkpointer
The graph is `START → agent → END`. Each prompt is a new graph run; LangGraph's checkpointer restores earlier messages. See [10](10-memory-and-persistence.md).

- **Consequence:** LangGraph's `recursion_limit` doesn't protect us (the whole loop is one step), so Harness enforces its own turn and time limits.
- **Consequence:** LangGraph's `interrupt()` doesn't fit — on resume LangGraph restarts the whole node, re-calling the model and losing progress inside it. Approvals and questions are plain terminal prompts instead ([03](03-guardrails-and-human-in-the-loop.md)).

### "No tool calls" means done
The model ends the loop by replying without tool calls. Standard `AIMessage.tool_calls` is checked — LangChain's standardised `normalized_finish_reason` exists, but `langchain-ollama` doesn't fill it, while `tool_calls` works on every provider.

### The system prompt is sent on every call, not stored
`[SystemMessage(prompt), *messages]` on each model call. The stored history stays clean and the prompt can change without rewriting history. It also keeps the start of every request identical — see caching in [09](09-context-caching-and-cost.md).

### Explain-then-act
The system prompt asks the model to write one sentence saying what it will do and why before every tool call; Harness prints it before the approval prompt.

### Limits end with a report, not a cut-off
`MAX_TURNS` (15 main / 8 per subagent) counts model calls per request. When a limit is hit (turns, time, or a loop stop), the agent gets one more call: "don't call any more tools, write your final report". Introduced after two workers in a real run hit their turn limit and returned only "Stopped", losing everything they'd found.

## Optimisations done

- Append-only history and a fixed prompt order → high provider cache hit rates (~73% measured on DeepSeek).
- Final-report-on-limit → no lost work at any limit.
- Per-request usage line (tokens, cache, cost) printed for every model call.
- Supports parallel tool calls *in one reply* from the model (they're executed in order today).

## Known limitations

- **"Says it will act, then doesn't":** a reply like "I will research X" with no tool call ends the loop. Seen with gemma on long contexts.
- **"Claims work it never did":** the loop can't verify claims ("created 25 files" when 13 were created).
- **Empty replies** (gemma's blank `ai>`) count as a final answer.
- Tool calls within one reply run **sequentially**.
- `finish_reason` (e.g. `length` = cut off) isn't checked.

## Future work

- Nudge on "announced but didn't act" (one automatic "you said you'd act but made no tool call"), or an explicit `finish` tool.
- Deterministic claim checks against the tool record (e.g. count successful `create_file` calls).
- One retry on empty replies; surface refusals.
- **Parallel tool execution within a reply** — designed, not built: approvals in order, then read-only tools run together via `asyncio.gather`, writes one at a time, results recorded in the original order. See [06](06-tool-execution.md#future-work).
- Check `finish_reason` and treat `length` as truncated.
