import asyncio
import os
import textwrap
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from langchain.messages import AIMessage, HumanMessage
from langchain_ollama import ChatOllama

from harness.graph import build_graph
from harness.guardrail import ask_permission
from harness.mcp import load_mcp_tools
from harness.skills import make_skill_tool

DEFAULT_MODEL = "gemma4:12b"
NUM_CTX = int(os.environ.get("HARNESS_NUM_CTX", 32768))  # Ollama context window, in tokens


def tokens_used(messages) -> int:
    """All tokens the model processed, including subagents."""
    total = 0
    for m in messages:
        if isinstance(m, AIMessage) and m.usage_metadata:
            total += m.usage_metadata["total_tokens"]
        if isinstance(getattr(m, "artifact", None), list):
            total += tokens_used(m.artifact)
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
    mcp_tools = await load_mcp_tools()
    skill_tool = make_skill_tool()
    extra_tools = [*mcp_tools, *([skill_tool] if skill_tool else [])]
    graph = build_graph(ChatOllama(model=model_name, num_ctx=NUM_CTX), approve=ask_permission, extra_tools=extra_tools)
    config = {"configurable": {"thread_id": "terminal"}}

    log_path = Path("logs") / f"session-{datetime.now():%Y%m%d-%H%M%S}.log"
    log_path.parent.mkdir(exist_ok=True)
    log = log_path.open("a")
    log.write(f"Harness session {datetime.now():%Y-%m-%d %H:%M:%S} model={model_name}\n")
    logged = 0

    print(f"Harness ({model_name}). Type /exit to quit.")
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

        result = await graph.ainvoke({"messages": [HumanMessage(prompt)]}, config)
        print(f"\nai> {result['messages'][-1].content}")
        used = context_used(result["messages"])
        print(f"\n[context {used:,} / {NUM_CTX:,} tokens ({used / NUM_CTX:.0%}) · session {tokens_used(result['messages']):,} tokens]")

        for m in result["messages"][logged:]:
            log.write(m.pretty_repr() + "\n")
            if isinstance(getattr(m, "artifact", None), list):  # subagent transcript
                log.write("----- subagent transcript -----\n")
                for s in m.artifact:
                    log.write(textwrap.indent(s.pretty_repr(), "    ") + "\n")
                log.write("----- end subagent -----\n")
        log.flush()
        logged = len(result["messages"])


def main() -> None:
    asyncio.run(run())


if __name__ == "__main__":
    main()
