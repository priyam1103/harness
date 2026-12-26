from langchain.messages import AIMessage, SystemMessage, ToolMessage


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
            messages.append(AIMessage(f"Stopped: reached the {max_turns}-turn limit."))
            break

        response = await model.ainvoke([SystemMessage(system_prompt), *messages])
        messages.append(response)

        if response.tool_calls:
            if response.text:
                print(f"\n{pad}ai> {response.text}", flush=True)
            for call in response.tool_calls:
                args = ", ".join(f"{k}={v!r}" for k, v in call["args"].items())
                print(f"\n{pad}● {call['name']}({args})", flush=True)
                if not approve(call):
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
