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
from harness.supervisor import watchdog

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
    config = {"configurable": {"thread_id": "terminal"}}

    log_path = Path("logs") / f"session-{datetime.now():%Y%m%d-%H%M%S}.log"
    log_path.parent.mkdir(exist_ok=True)
    log = log_path.open("a")
    log.write(f"Harness session {datetime.now():%Y-%m-%d %H:%M:%S} model={model_name} mode={mode}\n")
    logged = 0
    spent = 0.0

    print(f"Harness ({model_name}, {mode} mode). Type /exit to quit.")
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
        loop = asyncio.get_running_loop()
        watch = asyncio.create_task(watchdog())  # status every 30s, recovers stuck workers
        send = asyncio.create_task(graph.ainvoke({"messages": [HumanMessage(prompt)]}, config))
        loop.add_signal_handler(signal.SIGINT, send.cancel)  # Ctrl+C cancels this request, not Harness
        try:
            result = await send
        except asyncio.CancelledError:
            print("\ncancelled> stopped this request; your session is still here")
            continue
        except Exception as e:  # e.g. bad API key, rate limit, model offline
            print(f"\nerror> {type(e).__name__}: {e}")
            continue
        finally:
            loop.remove_signal_handler(signal.SIGINT)
            watch.cancel()
        print(f"\nai> {result['messages'][-1].content}")
        used = context_used(result["messages"])
        total = session_cost(result["messages"])
        print(f"\n[context {used:,} / {context_window:,} tokens ({used / context_window:.0%}) · session {tokens_used(result['messages']):,} tokens]")
        print(f"[time {time.perf_counter() - started:.1f}s · cost this send ${total - spent:.6f} · session ${total:.6f}]")
        spent = total

        for m in result["messages"][logged:]:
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
        logged = len(result["messages"])


def main() -> None:
    asyncio.run(run())


if __name__ == "__main__":
    main()
