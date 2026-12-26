import asyncio
import os
from datetime import datetime
from pathlib import Path

from langchain.messages import HumanMessage
from langchain_ollama import ChatOllama

from harness.graph import build_graph
from harness.guardrail import ask_permission
from harness.mcp import load_mcp_tools

DEFAULT_MODEL = "gemma4:12b"


async def run() -> None:
    model_name = os.environ.get("HARNESS_MODEL", DEFAULT_MODEL)
    mcp_tools = await load_mcp_tools()
    graph = build_graph(ChatOllama(model=model_name), approve=ask_permission, extra_tools=mcp_tools)
    config = {"configurable": {"thread_id": "terminal"}}

    log_path = Path("logs") / f"session-{datetime.now():%Y%m%d-%H%M%S}.log"
    log_path.parent.mkdir(exist_ok=True)
    log = log_path.open("a")
    log.write(f"Harness session {datetime.now():%Y-%m-%d %H:%M:%S} model={model_name}\n")
    logged = 0

    print(f"Harness ({model_name}). Type /exit to quit.")
    if mcp_tools:
        print(f"MCP tools: {', '.join(t.name for t in mcp_tools)}")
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

        for m in result["messages"][logged:]:
            log.write(m.pretty_repr() + "\n")
        log.flush()
        logged = len(result["messages"])


def main() -> None:
    asyncio.run(run())


if __name__ == "__main__":
    main()
