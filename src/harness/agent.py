import asyncio
import time
import uuid

from langchain.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from harness.loopguard import ESCALATE_AT, LoopGuard
from harness.registry import REGISTRY
from harness.toolcall import call_tool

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


async def run_agent(model, messages, tools, system_prompt, approve, max_turns, label="", on_loop=None,
                    deadline=None, checkpoint=None, status=None):
    """The agent loop. Returns only the new messages it added.
    on_loop(call) -> "continue" | "change" | "stop" decides what happens when a loop is detected;
    without it (workers, subagents) the agent is stopped and asked for a final report.
    deadline: time.monotonic() value after which the agent is asked for its final report.
    checkpoint: saves the messages after every step, so a failed agent can resume (see supervisor.py).
    status: progress the watchdog reads (step, last progress, waiting on the user)."""
    model = model.bind_tools(tools)
    by_name = {t.name: t for t in tools}
    pad = f"  ↳ [{label}] " if label else ""
    messages = list(messages)
    start = len(messages)
    guard = LoopGuard()
    turns = 0

    def step_done():  # after every model reply and tool result: save, and tell the watchdog we moved
        if checkpoint:
            checkpoint.save(messages)
        if status:
            status.step, status.last_progress = turns, time.monotonic()

    async def waiting_on_user(fn, call, what):  # the watchdog must not treat waiting for you as being stuck
        if status:
            status.waiting, status.waiting_on = True, what
        try:
            return await asyncio.to_thread(fn, call)
        finally:
            if status:
                status.waiting, status.waiting_on = False, None
                status.last_progress = time.monotonic()

    async def final_report(tag, nudge_text, fallback):
        # One last call, so the work done so far isn't lost: ask for a report instead of more tools.
        final = await model.ainvoke([SystemMessage(system_prompt), *messages, HumanMessage(nudge_text)])
        print(f"{pad}{usage_line(final)}", flush=True)
        text = final.text.strip()
        messages.append(AIMessage(
            f"[{tag}] {text}" if text else fallback,
            usage_metadata=final.usage_metadata,
            response_metadata=final.response_metadata,
        ))
        step_done()

    while True:
        turns += 1
        if turns > max_turns:
            await final_report(
                "turn limit reached",
                f"You reached the {max_turns}-turn limit. Don't call any more tools. "
                "Reply now with a final report of what you did and found so far.",
                f"Stopped: reached the {max_turns}-turn limit.",
            )
            break
        if deadline and time.monotonic() > deadline:
            await final_report(
                "time limit reached",
                "You reached your time limit. Don't call any more tools. "
                "Reply now with a final report of what you did and found so far.",
                "Stopped: reached the time limit.",
            )
            break

        response = await model.ainvoke([SystemMessage(system_prompt), *messages])
        messages.append(response)
        print(f"{pad}{usage_line(response)}", flush=True)

        # Calls whose arguments weren't valid JSON land in invalid_tool_calls, not tool_calls.
        # Store them as normal tool calls (raw text kept) so every provider sees each answer's matching call.
        invalid_ids = set()
        if response.invalid_tool_calls:
            for bad in response.invalid_tool_calls:
                call_id = bad.get("id") or f"invalid-{uuid.uuid4().hex[:8]}"
                invalid_ids.add(call_id)
                response.tool_calls.append(
                    {"name": bad.get("name") or "unknown", "args": {"invalid_json": bad.get("args") or ""}, "id": call_id, "type": "tool_call"}
                )
            response.invalid_tool_calls = []
        calls = response.tool_calls
        step_done()  # saved with its tool calls still unanswered: recovery knows they were interrupted
        if not calls:
            break

        if response.text:
            print(f"\n{pad}ai> {response.text}", flush=True)
        stopped = False
        for call in calls:
            if stopped:  # every tool call needs an answer, even after a stop
                messages.append(ToolMessage("Not run: stopped because of a loop.", tool_call_id=call["id"]))
                continue
            invalid = call["id"] in invalid_ids
            args = ", ".join(f"{k}={v!r}" for k, v in call["args"].items())

            if guard.should_escalate(call):
                async with PROMPT_LOCK:
                    print(f"\n{pad}⚠ loop: {call['name']}({args}) repeated {ESCALATE_AT}× with the same result", flush=True)
                    choice = await waiting_on_user(on_loop, call, f"loop decision on {call['name']}") if on_loop else "stop"
                guard.reset(call)
                if choice == "stop":
                    messages.append(ToolMessage("Not run: stopped because of a loop.", tool_call_id=call["id"]))
                    stopped = True
                    continue
                if choice == "change":
                    messages.append(ToolMessage(
                        "Not run. The user says you are stuck repeating this call: try a different approach.",
                        tool_call_id=call["id"],
                    ))
                    continue
                # "continue": run it as normal

            if invalid or call["name"] not in by_name:  # nothing to run: explain, so the model can fix it
                print(f"\n{pad}● {call['name']}({args})", flush=True)
                print(f"{pad}  ⚠ invalid tool call", flush=True)
                if invalid:
                    error = (f"Your call to {call['name']} had arguments that aren't valid JSON: {call['args']['invalid_json']}. "
                             "Send the call again with valid JSON arguments.")
                else:
                    error = (f"There's no tool named {call['name']!r}. "
                             f"Available tools: {', '.join(by_name)}.")
                msg = ToolMessage(error, tool_call_id=call["id"], status="error")
                note = guard.record(call, msg.text)
            else:
                async with PROMPT_LOCK:
                    print(f"\n{pad}● {call['name']}({args})", flush=True)
                    # in a thread, so other workers keep running while you answer
                    allowed = await waiting_on_user(approve, call, f"Allow? {call['name']}({args})")
                if not allowed:
                    msg = ToolMessage("User denied permission for this action.", tool_call_id=call["id"])
                    note = None
                else:
                    # waiting for your answer, or for its own workers or subagents, isn't being stuck
                    asking_you = REGISTRY.spec(call["name"]).waits and status
                    if asking_you:
                        status.waiting = True
                        status.waiting_on = "ask_user question" if call["name"] == "ask_user" else "workers"
                    if status:  # the watchdog shows which tool is running, and for how long
                        status.tool, status.tool_started = call["name"], time.monotonic()
                    try:  # rate limits, timeout, safe retries; always returns a ToolMessage
                        msg = await call_tool(by_name[call["name"]], call, deadline, pad)
                    finally:
                        if status:
                            status.tool = None
                        if asking_you:
                            status.waiting, status.waiting_on, status.last_progress = False, None, time.monotonic()
                    note = guard.record(call, msg.text)
            if note:
                print(f"{pad}  ⚠ repeat: {call['name']}({args}) returned the same result again", flush=True)
                msg.content = msg.content + note if isinstance(msg.content, str) else [*msg.content, {"type": "text", "text": note}]
            lines = msg.text.splitlines() or [""]
            more = f" (+{len(lines) - 1} lines)" if len(lines) > 1 else ""
            print(f"{pad}  ⎿ {lines[0][:100]}{more}", flush=True)
            messages.append(msg)
            step_done()

        if stopped:
            await final_report(
                "loop detected",
                "You were stopped for repeating the same tool call with the same result. Don't call any more "
                "tools. Reply now with a final report of what you did and found so far.",
                "Stopped: loop detected.",
            )
            break

    return messages[start:]
