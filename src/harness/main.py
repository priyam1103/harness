import asyncio
import os
import signal
import textwrap
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from langchain.messages import AIMessage, HumanMessage

from harness.agent import usage_line
from harness.graph import build_graph
from harness.guardrail import ask_loop, ask_permission
from harness.mcp import load_mcp_tools
from harness.models import load_model
from harness.skills import make_skill_tool
from harness import store
from harness.supervisor import answer_interrupted_calls, watchdog

DEFAULT_MODEL = "openrouter:deepseek/deepseek-v4.1-flash-1214"

def tokens_used(messages) -> int:
    """All tokens the model processed, including subagents."""
    total = 0
    for m in messages:
        if isinstance(m, AIMessage) and m.usage_metadata:
            total += m.usage_metadata["total_tokens"]
        if isinstance(getattr(m, "artifact", None), list):
            total += tokens_used(m.artifact)
    return total


def session_cost(messages) -> float:
    """All money spent on model calls, in USD, including subagents (OpenRouter reports it)."""
    total = 0.0
    for m in messages:
        if isinstance(m, AIMessage):
            total += m.response_metadata.get("cost", 0.0)
        if isinstance(getattr(m, "artifact", None), list):
            total += session_cost(m.artifact)
    return total


async def keep_interrupted_work(graph, config, thread, why: str, status: str):
    """A cancelled or failed request never finishes its graph step, so LangGraph doesn't save its work.
    Copy that work from the thread file (saved after every step) into the chat, with a note saying where it
    stopped, so the next message ("continue", "what happened?") can see it. Returns the messages added."""
    chat = (await graph.aget_state(config)).values.get("messages", [])
    saved = thread.load() or []
    work = saved[len(chat):] if len(saved) > len(chat) else []
    work = answer_interrupted_calls([*chat, *work])[len(chat):]  # every tool call needs an answer
    steps = sum(1 for m in work if isinstance(m, AIMessage))
    unfinished = [a for a in thread.agents() if a.data().get("status") in store.UNFINISHED]
    note = f"[{why} after {steps} step(s). The work done so far is above."
    if unfinished:
        note += (" Unfinished subagents: " + ", ".join(f"{a.id} ({a.data().get('title')})" for a in unfinished)
                 + ". Use list_agents / read_agent to see what they did and resume_agent to continue them,"
                 " instead of starting over.")
    note += "]"
    added = [*work, AIMessage(note)]
    await graph.aupdate_state(config, {"messages": added}, as_node="agent")
    thread.save([*chat, *added])
    thread.set(status=status)
    return added


def context_used(messages) -> int:
    """Size of the main agent's last call: its whole context so far."""
    for m in reversed(messages):
        if isinstance(m, AIMessage) and m.usage_metadata:
            return m.usage_metadata["total_tokens"]
    return 0


async def run() -> None:
    load_dotenv()
    model_name = os.environ.get("HARNESS_MODEL", DEFAULT_MODEL)
    model, context_window, model_name = load_model(model_name)
    mcp_tools = await load_mcp_tools()
    skill_tool = make_skill_tool()
    extra_tools = [*mcp_tools, *([skill_tool] if skill_tool else [])]
    mode = os.environ.get("HARNESS_MODE", "single")  # single | orchestrate
    graph = build_graph(model, approve=ask_permission, extra_tools=extra_tools, mode=mode, on_loop=ask_loop)
    thread = store.start_thread(model=model_name, mode=mode)  # one chat = one thread file
    config = {"configurable": {"thread_id": thread.id}}

    log_path = Path("logs") / f"session-{datetime.now():%Y%m%d-%H%M%S}.log"
    log_path.parent.mkdir(exist_ok=True)
    log = log_path.open("a")
    log.write(f"Harness session {datetime.now():%Y-%m-%d %H:%M:%S} model={model_name} mode={mode}\n")
    logged = 0
    spent = 0.0

    def write_log(messages):
        for m in messages:
            log.write(m.pretty_repr() + "\n")
            if isinstance(m, AIMessage):
                log.write(usage_line(m) + "\n")
            if isinstance(getattr(m, "artifact", None), list):  # subagent transcript
                log.write("----- subagent transcript -----\n")
                for s in m.artifact:
                    log.write(textwrap.indent(s.pretty_repr(), "    ") + "\n")
                    if isinstance(s, AIMessage):
                        log.write("    " + usage_line(s) + "\n")
                log.write("----- end subagent -----\n")
        log.flush()

    print(f"Harness ({model_name}, {mode} mode). Thread {thread.id}. Type /exit to quit.")
    if mcp_tools:
        print(f"MCP tools: {', '.join(t.name for t in mcp_tools)}")
    if skill_tool:
        print(f"Skills: {len(list(Path('skills').glob('*/SKILL.md')))} found in skills/")
    while True:
        try:
            prompt = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not prompt:
            continue
        if prompt == "/exit":
            break

        started = time.perf_counter()
        thread.new_request()
        loop = asyncio.get_running_loop()
        watch = asyncio.create_task(watchdog())  # status every 30s, recovers stuck workers
        send = asyncio.create_task(graph.ainvoke({"messages": [HumanMessage(prompt)]}, config))
        loop.add_signal_handler(signal.SIGINT, send.cancel)  # Ctrl+C cancels this request, not Harness
        try:
            result = await send
        except (asyncio.CancelledError, Exception) as e:  # Ctrl+C, or e.g. bad API key, model offline
            cancelled = isinstance(e, asyncio.CancelledError)
            print("\ncancelled> stopped this request" if cancelled else f"\nerror> {type(e).__name__}: {e}")
            why, status = ("Cancelled by the user", "cancelled") if cancelled else (f"Failed ({type(e).__name__}: {e})", "failed")
            try:  # keep what it did, so "continue" picks up from here
                added = await keep_interrupted_work(graph, config, thread, why, status)
                print(f"  kept {len(added) - 1} message(s) of work in the chat; say 'continue' to pick up from here")
                write_log([HumanMessage(prompt), *added])
                logged = len((await graph.aget_state(config)).values.get("messages", []))
            except Exception as keep_error:
                print(f"  (couldn't keep the interrupted work: {type(keep_error).__name__}: {keep_error})")
            continue
        finally:
            loop.remove_signal_handler(signal.SIGINT)
            watch.cancel()
        thread.set(status="done")
        print(f"\nai> {result['messages'][-1].content}")
        used = context_used(result["messages"])
        total = session_cost(result["messages"])
        print(f"\n[context {used:,} / {context_window:,} tokens ({used / context_window:.0%}) · session {tokens_used(result['messages']):,} tokens]")
        print(f"[time {time.perf_counter() - started:.1f}s · cost this send ${total - spent:.6f} · session ${total:.6f}]")
        spent = total

        write_log(result["messages"][logged:])
        logged = len(result["messages"])


def main() -> None:
    asyncio.run(run())


if __name__ == "__main__":
    main()
