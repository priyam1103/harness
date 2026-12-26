import asyncio

from langchain.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

# One permission prompt at a time, so parallel workers don't talk over each other.
PROMPT_LOCK = asyncio.Lock()


def usage_line(msg) -> str:
    """One line of token and cache stats for a single model request."""
    u = msg.usage_metadata
    if not u:
        return "[request: no usage reported]"
    meta = msg.response_metadata
    cache = u.get("input_token_details")
    reasoning = u.get("output_token_details", {}).get("reasoning")
    parts = [
        f"model {meta.get('model_name', '?')}",
        f"in {u['input_tokens']:,}",
        f"cache read {cache.get('cache_read', 0):,} / write {cache.get('cache_creation', 0):,}" if cache else "cache n/a",
        f"out {u['output_tokens']:,}" + (f" (reasoning {reasoning:,})" if reasoning else ""),
    ]
    if meta.get("prompt_eval_duration"):  # Ollama: drops sharply when its prompt cache is reused
        parts.append(f"prompt eval {meta['prompt_eval_duration'] / 1e6:,.0f} ms")
    parts.append(f"cost ${meta['cost']:.6f}" if "cost" in meta else "cost $0 (local)")
    return "[request: " + " · ".join(parts) + "]"


async def run_agent(model, messages, tools, system_prompt, approve, max_turns, label=""):
    """The agent loop. Returns only the new messages it added."""
    model = model.bind_tools(tools)
    by_name = {t.name: t for t in tools}
    pad = f"  ↳ [{label}] " if label else ""
    messages = list(messages)
    start = len(messages)
    turns = 0

    while True:
        turns += 1
        if turns > max_turns:
            # One last call, so the work done so far isn't lost: ask for a report instead of more tools.
            nudge = HumanMessage(
                f"You reached the {max_turns}-turn limit. Don't call any more tools. "
                "Reply now with a final report of what you did and found so far."
            )
            final = await model.ainvoke([SystemMessage(system_prompt), *messages, nudge])
            print(f"{pad}{usage_line(final)}", flush=True)
            text = final.text.strip()
            messages.append(AIMessage(
                f"[turn limit reached] {text}" if text else f"Stopped: reached the {max_turns}-turn limit.",
                usage_metadata=final.usage_metadata,
                response_metadata=final.response_metadata,
            ))
            break

        response = await model.ainvoke([SystemMessage(system_prompt), *messages])
        messages.append(response)
        print(f"{pad}{usage_line(response)}", flush=True)

        if response.tool_calls:
            if response.text:
                print(f"\n{pad}ai> {response.text}", flush=True)
            for call in response.tool_calls:
                args = ", ".join(f"{k}={v!r}" for k, v in call["args"].items())
                async with PROMPT_LOCK:
                    print(f"\n{pad}● {call['name']}({args})", flush=True)
                    # in a thread, so other workers keep running while you answer
                    allowed = await asyncio.to_thread(approve, call)
                if not allowed:
                    msg = ToolMessage("User denied permission for this action.", tool_call_id=call["id"])
                else:
                    try:
                        msg = await by_name[call["name"]].ainvoke({**call, "type": "tool_call"})
                    except Exception as e:
                        msg = ToolMessage(f"Error: {e}", tool_call_id=call["id"])
                lines = msg.text.splitlines() or [""]
                more = f" (+{len(lines) - 1} lines)" if len(lines) > 1 else ""
                print(f"{pad}  ⎿ {lines[0][:100]}{more}", flush=True)
                messages.append(msg)
            continue

        break

    return messages[start:]
